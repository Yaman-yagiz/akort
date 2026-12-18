"""Training job creation, preflight check and lifecycle."""

from __future__ import annotations

import asyncio
import math
import re
import uuid
from typing import Any, Final

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    PreconditionError,
    ResourceExhaustedError,
    ValidationError,
)
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.dataset import Dataset, DatasetVersion
from app.models.enums import (
    DatasetVersionStatus,
    JobErrorCode,
    JobStatus,
    Modality,
    TaskType,
    TrainingStage,
)
from app.models.model import BaseModelCatalog, FineTunedModel
from app.models.outputs import Checkpoint
from app.models.training import JobEvent, TrainingJob, TrainingRun
from app.schemas.training import JobCreate, PreflightIssue, PreflightRequest, PreflightResult
from app.services import (
    dataset_facts,
    gpu_devices,
    hardware,
    hf_import,
    job_state,
    nodes,
    training_backend,
    training_defaults,
)
from app.services.credentials import get_hf_token, hf_token_configured
from app.services.disk import disk_status
from app.services.duration_estimate import estimate_duration
from app.services.vram import (
    CHUNKED_LOSS_TEMPLATES,
    EAGER_ATTENTION_FAMILIES,
    ModelShape,
    VramEstimate,
    activation_shape,
    downscale_config,
    estimate_vram,
    unsloth_host_seq_limit,
)
from app.templates import get_template
from app.templates.common_config import LoraConfig, resolve_target_modules

log = get_logger(__name__)

# Enabled modalities. Audio was enabled in Phase 7, vision and tabular in Phase 9.
ENABLED_MODALITIES = {
    Modality.TEXT,
    Modality.AUDIO,
    Modality.IMAGE,
    Modality.TABULAR,
}


def model_shape(base_model: BaseModelCatalog) -> ModelShape:
    return ModelShape(
        param_count=int(base_model.param_count),
        hidden_size=int(base_model.hidden_size or 2048),
        num_layers=int(base_model.num_layers or 24),
        vocab_size=int(base_model.vocab_size or 32000),
        num_attention_heads=int(base_model.num_attention_heads or 32),
        num_key_value_heads=(
            int(base_model.num_key_value_heads) if base_model.num_key_value_heads else None
        ),
        context_length=int(base_model.context_length or 0),
        eager_attention=str(base_model.family or "").lower() in EAGER_ATTENTION_FAMILIES,
        tied_embeddings=base_model.tie_word_embeddings,
    )


def _config_target_modules(config: Any) -> list[str]:
    if isinstance(config, LoraConfig):
        return resolve_target_modules(config)
    preset = getattr(config, "target_modules_preset", None)
    if preset is None:
        return []
    return resolve_target_modules(
        LoraConfig(
            lora_r=getattr(config, "lora_r", 16),
            lora_alpha=getattr(config, "lora_alpha", 32),
            target_modules_preset=preset,
            target_modules=list(getattr(config, "target_modules", []) or []),
        )
    )


def _adapts_lm_head(config: Any) -> bool:
    """Whether the output layer (`lm_head`) is trained by the adapter or via `modules_to_save`.

    If so, the chunked loss is not applied (training/common/chunked_loss.py):
    the full-logit estimate applies.
    """
    modules = {*_config_target_modules(config), *(getattr(config, "modules_to_save", None) or [])}
    return "lm_head" in modules


def estimate_total_steps(
    *, row_count: int, num_epochs: float, effective_batch: int, max_steps: int | None
) -> int:
    steps_per_epoch = max(1, math.ceil(row_count / max(1, effective_batch)))
    total = max(1, int(steps_per_epoch * num_epochs))
    return min(total, max_steps) if max_steps else total


def train_row_count(version: DatasetVersion) -> int:
    """Number of rows REALLY used in training: only the train split.

    The step estimate used to use the version's TOTAL row count (validation and
    test included); in a run without `max_steps` the estimate came out ~25% too
    high, and the ETA and progress bar were wrong accordingly. If split counts
    are known, train is used; if not, the total (old behaviour) - no made-up
    ratio is applied.
    """
    counts = ((version.stats_json or {}).get("split") or {}).get("counts") or {}
    train = counts.get("train")
    if isinstance(train, int) and not isinstance(train, bool) and train > 0:
        return train
    return int(version.row_count or 0)


# If a template's config has a `dataset_format` field (SFT) and the client did
# NOT SEND it, the value comes from the dataset's STORED format.
def resolve_dataset_format(
    spec: Any, raw_config: dict[str, Any], resolved: dict[str, Any], dataset_format: str
) -> None:
    """Ties the config's `dataset_format` to the dataset's stored format.

    Happened live (BUG-22): a dataset in `messages` format passed preflight
    with the default config (`dataset_format="instruction"`); the training
    script read the rows as `instruction` and trained on EMPTY prompts/answers.
    The dataset's format is determined once at validation and is the single
    source of truth: if the client did not send the field at all, that is used.
    If the client EXPLICITLY sent a different value, preflight reports it as
    an error (`dataset_format_config_mismatch`); it is not fixed silently.
    """
    if "dataset_format" not in spec.config_model.model_fields:
        return
    if "dataset_format" in raw_config:
        return
    if dataset_format in training_defaults.enum_options(spec.config_model, "dataset_format"):
        resolved["dataset_format"] = dataset_format


def preview_fingerprint_for_request(
    *,
    template_key: str,
    raw_config: dict[str, Any],
    dataset_version_id: uuid.UUID | None,
    base_model_id: uuid.UUID | None,
    dataset_format: str,
    node: Any | None = None,
) -> str:
    """The fingerprint the preview endpoint would produce, from the raw request config.

    The preview endpoint and `create_job` apply the same resolution (schema
    defaults + dataset format); this helper gathers both into one call.
    """
    from app.services.tokenization import preview_fingerprint

    spec = get_template(template_key)
    resolved = spec.parse_config(
        training_defaults.fill_hardware_defaults(spec, raw_config, node)
    ).model_dump()
    resolve_dataset_format(spec, raw_config, resolved, dataset_format)
    return preview_fingerprint(
        template_key=spec.key,
        dataset_version_id=dataset_version_id,
        base_model_id=base_model_id,
        config=resolved,
    )


def _is_full_finetune(config: Any) -> bool:
    """Whether the template trains ALL weights rather than a LoRA adapter."""
    return not isinstance(config, LoraConfig) and not hasattr(config, "lora_r")


async def _node_capacity_mb(node: Any | None) -> tuple[int, str]:
    """Memory capacity preflight compares against, and its source (M6).

    The SINGLE source is `services/hardware.usable_memory_mb`: the Hardware page
    uses the same ratio. If the measured memory of the node that will take the
    job is known, that is used; otherwise the active hardware profile
    (selection -> measurement -> explicitly marked fallback). The fallback used
    to be `settings.gpu_vram_total_mb` (8188) and could contradict the
    capacity page (BUG-DEPLOY-6).
    """
    total = int(getattr(node, "vram_total_mb", 0) or 0) if node is not None else 0
    if total > 0:
        unified = bool(getattr(node, "unified_memory", False))
        source = "node_unified_memory" if unified else "node"
        return hardware.usable_memory_mb(total, unified_memory=unified), source
    profile, profile_source = await hardware.resolve_active_profile()
    return profile.usable_memory_mb, f"profile:{profile_source}"


async def _device_capacity(
    session: AsyncSession, node: Any | None, requested: int | None
) -> tuple[int, str, int, int, int | None]:
    """Preflight capacity, memory held by sessions, and the card.

    Returns: (usable memory, source, MB held by sessions, session count, card).
    With a single card, the node's memory (as before). With several cards, the
    requested card's memory; for an Automatic job, the memory of the card with
    the most room left after subtracting sessions: the runner also places the
    job there (services/gpu_devices).
    """
    from app.services.inference_capacity import reserved_by_sessions_mb

    devices = gpu_devices.node_devices(node)
    if len(devices) <= 1:
        capacity_mb, source = await _node_capacity_mb(node)
        reserved_mb, count = await reserved_by_sessions_mb(
            session, total_mb=int(getattr(node, "vram_total_mb", 0) or capacity_mb)
        )
        return capacity_mb, source, reserved_mb, count, devices[0].index if devices else None
    unified = bool(getattr(node, "unified_memory", False))
    options: list[tuple[int, str, int, int, int | None]] = []
    for device in devices:
        if requested is not None and device.index != requested:
            continue
        total = int(device.memory_total_mb or 0)
        usable = hardware.usable_memory_mb(total, unified_memory=unified)
        reserved_mb, count = await reserved_by_sessions_mb(
            session, total_mb=total, device_index=device.index
        )
        options.append((usable, "node_device", reserved_mb, count, device.index))
    if not options:
        capacity_mb, source = await _node_capacity_mb(node)
        return capacity_mb, source, 0, 0, None
    return max(options, key=lambda o: (o[0] - o[2], -(o[4] or 0)))


async def _load_dataset_version(
    session: AsyncSession, version_id: uuid.UUID
) -> tuple[DatasetVersion, Dataset]:
    version = (
        await session.execute(select(DatasetVersion).where(DatasetVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Dataset version not found.")
    dataset = (
        await session.execute(select(Dataset).where(Dataset.id == version.dataset_id))
    ).scalar_one()
    return version, dataset


async def _load_base_model(session: AsyncSession, base_model_id: uuid.UUID) -> BaseModelCatalog:
    model = (
        await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.id == base_model_id))
    ).scalar_one_or_none()
    if model is None:
        raise NotFoundError("Base model not found.")
    return model


# bitsandbytes depends on CUDA kernels. These options do not work without it;
# the `paged_*` and `*_8bit` optimizers depend on the same package too.
# The single source is `app.services.nodes`: the same check is used in the
# capacity calculation, training preflight and evaluation. The old names are
# kept so that callers using this module internally do not change.
BITSANDBYTES_QUANTIZATIONS = nodes.BITSANDBYTES_QUANTIZATIONS
_needs_bitsandbytes = nodes.needs_bitsandbytes
_current_node = nodes.current_node


def _quantization_allowed(quantization: str, supported: list[str]) -> bool:
    """Can the selected quantization be used with this base model?

    TWO vocabularies are mixed in the catalog. Template enums say `none` for
    "no quantization"; the training quantization catalog says the same thing
    together with its dtype: `none-bf16`, `none-fp16`, `none-fp32`. 11 of the
    18 base models carry `none`, 4 carry `none-bf16/fp16`.

    Since both mean the same thing, they are treated as equal in comparison.
    Converting the data to a single vocabulary would be cleaner but would
    require changing existing records with a migration; the equivalence is
    established here and `test_base_model_quantizations_are_known` prevents
    going outside both vocabularies.
    """
    return training_defaults.quantization_allowed(quantization, supported)


# Templates that are in the registry but cannot be queued as a TRAINING job.
# `evaluation-only` is the runner of the evaluation pipeline; when it was
# submitted as a training job, `evaluate.py` looked for `eval_run_id` and
# failed every time with a KeyError (BUG-23).
NON_TRAINING_TEMPLATES: dict[str, str] = {
    "evaluation-only": (
        "'evaluation-only' is not a training template; evaluations are started "
        "from the Evaluations page (POST /evaluations)."
    ),
}


async def _quota_issue(session: AsyncSession, project_id: uuid.UUID) -> PreflightIssue | None:
    """Preflight error if the quota is exceeded; the rule lives in `quotas.assert_within`."""
    from app.services import quotas

    try:
        await quotas.assert_within(session, project_id)
    except ConflictError as error:
        return PreflightIssue(
            code=error.code or "quota_exceeded",
            severity="error",
            message=str(error),
            detail=dict(error.detail or {}),
        )
    return None


def validation_row_count(version: DatasetVersion) -> int:
    counts = ((version.stats_json or {}).get("split") or {}).get("counts") or {}
    return int(counts.get("validation") or 0)


EARLY_STOPPING_WITHOUT_VALIDATION = (
    "Early stopping needs a validation split; the validation split of this "
    "dataset version is empty. Fix the split ratios or set "
    "`early_stopping_patience` to 0."
)


def early_stopping_issue(
    resolved: dict[str, Any], version: DatasetVersion
) -> PreflightIssue | None:
    """Early stopping requested but there is no validation split (BUG-9).

    This check existed only at job creation: preflight showed "Start" as green,
    and clicking it returned 422. Both paths use the same rule.
    """
    if not int(resolved.get("early_stopping_patience") or 0):
        return None
    if validation_row_count(version):
        return None
    counts = ((version.stats_json or {}).get("split") or {}).get("counts") or {}
    return PreflightIssue(
        code="early_stopping_without_validation",
        severity="error",
        message=EARLY_STOPPING_WITHOUT_VALIDATION,
        field="early_stopping_patience",
        detail={"counts": counts},
        fix={"early_stopping_patience": 0},
    )


async def host_ram_issue(
    estimate: VramEstimate,
    *,
    shape: ModelShape,
    batch_size: int,
    seq_len: int,
    config_fields: set[str],
) -> PreflightIssue | None:
    """Whether the job's host RAM need fits the job container's limit.

    Unsloth checkpointing offloads layer boundaries to host RAM: with a long
    context the limit is host RAM, not the GPU (Arch, 15 GB RAM, 8 GB card:
    Qwen3-1.7B used half the GPU at 16K tokens while the container was
    OOMKilled at 24K). On the Hugging Face path the need does not depend on
    the context (`HF_LLM_HOST_BASE_MB`); on a desktop the automatic limit can
    drop below it (2026-10-13: the job was OOMKilled after 4.5 minutes). That
    path has no fix suggestion.
    The limit comes from the settings (`local_docker.configured_job_memory_limit_mb`):
    if a fixed limit is exceeded the job is stopped for sure (error); the
    automatic limit depends on the free memory seen when the job starts
    (warning). On unified memory this share is added to the GPU estimate; it
    is not checked separately.
    """
    if estimate.host_ram_mb is None:
        return None
    from app.compute import local_docker

    try:
        available: int | None = await asyncio.to_thread(local_docker.available_memory_mb)
    except Exception:  # psutil could not be read: no measurement, no warning
        available = None
    limit, source = local_docker.configured_job_memory_limit_mb(available)
    budget = limit if limit is not None else (available if source == "kapali" else None)
    needed = round(estimate.host_ram_mb)
    if budget is None or needed <= budget:
        return None
    fixed = source == "sabit"
    unsloth = estimate.backend == "unsloth"
    fix = None
    if unsloth:
        # If the formula was raised by measurement (calibration) the budget shrinks
        # by the same ratio; otherwise the suggested length would still not fit.
        fitting_seq = unsloth_host_seq_limit(
            shape, budget_mb=budget / estimate.host_ram_ratio, batch_size=batch_size
        )
        if "max_seq_length" in config_fields and 128 <= fitting_seq < seq_len:
            fix = {"max_seq_length": fitting_seq}
    detail: dict[str, Any] = {
        "estimate_mb": needed,
        "budget_mb": budget,
        "available_mb": available,
        "limit_source": source,
    }
    if not unsloth:
        detail["variant"] = "hf"
    if fixed:
        message = (
            f"With these settings Unsloth uses ~{needed} MB of host RAM (layer boundaries "
            f"are offloaded to the host); the job container limit is {budget} MB. The "
            "job will be stopped for running out of host RAM."
            if unsloth
            else f"Training uses ~{needed} MB of host RAM; the job container limit is "
            f"{budget} MB. The job will be stopped for running out of host RAM."
        )
        return PreflightIssue(
            code="host_ram_exceeded",
            severity="error",
            message=message,
            field="max_seq_length" if unsloth else None,
            detail=detail,
            fix=fix,
        )
    message = (
        f"With these settings Unsloth uses ~{needed} MB of host RAM (layer boundaries "
        f"are offloaded to the host); right now {budget} MB of free memory can be "
        "given to the job. If memory is not freed, the job will be stopped for "
        "running out of host RAM."
        if unsloth
        else f"Training uses ~{needed} MB of host RAM; right now {budget} MB of free "
        "memory can be given to the job. Close other applications to free memory, "
        "otherwise the job will be stopped for running out of host RAM."
    )
    return PreflightIssue(
        code="host_ram_tight",
        severity="warning",
        message=message,
        field="max_seq_length" if unsloth else None,
        detail=detail,
        fix=fix,
    )


def context_length_issue(
    shape: ModelShape, *, seq_len: int, config_fields: set[str]
) -> PreflightIssue | None:
    """Whether the sequence length exceeds the context the model supports (warning).

    Position encoding does not generalize to lengths unseen in training; once
    the schema limit went up to 32K, this setting would silently lose quality
    on a model with a small context.
    """
    if shape.context_length <= 0 or seq_len <= shape.context_length:
        return None
    return PreflightIssue(
        code="seq_exceeds_model_context",
        severity="warning",
        message=(
            f"max_seq_length is {seq_len}; the model was trained with a context of at most "
            f"{shape.context_length} tokens. Position encoding may break down on "
            "longer sequences."
        ),
        field="max_seq_length",
        detail={"max_seq_length": seq_len, "context_length": shape.context_length},
        fix=(
            {"max_seq_length": shape.context_length} if "max_seq_length" in config_fields else None
        ),
    )


# In the RoBERTa family the position table starts with a padding offset: 512 of
# the 514 positions are for the sequence (`padding_idx + 1`).
_POSITION_OFFSET_FAMILIES = frozenset({"roberta", "xlm-roberta", "camembert"})


def encoder_positions_issue(
    base_model: BaseModelCatalog, *, seq_len: int, config_fields: set[str]
) -> PreflightIssue | None:
    """Whether the sequence length exceeds the encoder's position table (ERROR).

    For a causal LM this is a warning (position encoding may not generalize to
    long sequences). In an encoder with an absolute position table (BERT,
    RoBERTa) a position outside the table crashes training with an index
    error; once the schema limit went up to 8,192 (GitHub #3), on a model with
    512 positions this would only show up in the container.
    """
    positions = int(base_model.context_length or 0)
    if positions <= 0:
        return None
    if str(base_model.family or "").lower() in _POSITION_OFFSET_FAMILIES:
        positions -= 2
    if seq_len <= positions:
        return None
    return PreflightIssue(
        code="seq_exceeds_model_positions",
        severity="error",
        message=(
            f"max_seq_length is {seq_len}; this encoder model has at most {positions} "
            "positions. Training on a longer sequence stops with an index error."
        ),
        field="max_seq_length",
        detail={"max_seq_length": seq_len, "context_length": positions},
        fix={"max_seq_length": positions} if "max_seq_length" in config_fields else None,
    )


# Catalog tasks expected by text-generating (causal LM) templates.
_CAUSAL_TASKS = frozenset({"llm-sft", "llm-preference", "llm-pretrain"})


def model_template_issues(spec: Any, base_model: BaseModelCatalog) -> list[PreflightIssue]:
    """Can the base model be trained with this template (BUG-3)?

    The catalog lists each model's modality and task types; preflight did not
    look at them. An encoder (MiniLM) was queued for `llm-sft-lora` and failed
    while loading the model or at the first step.

    A definite mismatch is an ERROR (different modality; a non-generating
    model for a text-generating template). A model not marked for that task
    in the catalog but architecturally able to work gets only a WARNING: the
    catalog may be incomplete.
    """
    issues: list[PreflightIssue] = []
    if base_model.weights_format == "gguf":
        # GGUF is a quantized inference format (llama.cpp does not compute gradients,
        # ADR-0009); a local GGUF sits in the catalog only for sessions (GitHub #4).
        return [
            PreflightIssue(
                code="gguf_not_trainable",
                severity="error",
                message=(
                    f"'{base_model.display_name}' is a GGUF model: quantized weights cannot "
                    "be trained. Add the Hugging Face folder (safetensors) of the same "
                    "model to the catalog and use the GGUF in an inference session."
                ),
                field="base_model_id",
                detail={"model_name": base_model.display_name},
            )
        ]
    model_modality = str(base_model.modality or "")
    if model_modality and model_modality != str(spec.modality):
        issues.append(
            PreflightIssue(
                code="model_modality_mismatch",
                severity="error",
                message=(
                    f"'{base_model.display_name}' is a '{model_modality}' model; the "
                    f"'{spec.key}' template expects a '{spec.modality}' model."
                ),
                field="base_model_id",
                detail={
                    "model_name": base_model.display_name,
                    "model_modality": model_modality,
                    "template_key": spec.key,
                    "template_modality": str(spec.modality),
                },
            )
        )
        return issues
    tasks = {str(task) for task in (base_model.task_types or [])}
    if not tasks:
        return issues
    if spec.produces_causal_lm and not tasks & _CAUSAL_TASKS:
        issues.append(
            PreflightIssue(
                code="model_template_mismatch",
                severity="error",
                message=(
                    f"'{spec.key}' needs a text-generating (causal LM) base model; "
                    f"'{base_model.display_name}' is catalogued for these tasks: "
                    f"{', '.join(sorted(tasks))}."
                ),
                field="base_model_id",
                detail={
                    "model_name": base_model.display_name,
                    "template_key": spec.key,
                    "model_tasks": sorted(tasks),
                    "template_task": str(spec.task_type),
                },
            )
        )
    elif str(spec.task_type) not in tasks:
        issues.append(
            PreflightIssue(
                code="model_task_unverified",
                severity="warning",
                message=(
                    f"'{base_model.display_name}' is not marked for the '{spec.task_type}' task "
                    "in the catalog; it works if the architecture fits, but it has not "
                    "been verified."
                ),
                field="base_model_id",
                detail={
                    "model_name": base_model.display_name,
                    "model_tasks": sorted(tasks),
                    "template_task": str(spec.task_type),
                },
            )
        )
    return issues


async def egress_preflight_issues(
    session: AsyncSession, base_model_id: uuid.UUID | None
) -> list[PreflightIssue]:
    """Can the job run while ALLOW_TRAINING_EGRESS=false (compute/egress.py)?

    local-docker: if the model is not in the shared HF cache, the job fails at
    the download step; this is said before the job is queued. local-process:
    network-level isolation is not possible; this is written explicitly as a
    warning.
    """
    import asyncio

    from app.compute import egress

    if settings.allow_training_egress:
        return []
    base_model = await session.get(BaseModelCatalog, base_model_id) if base_model_id else None
    findings = await asyncio.to_thread(
        egress.preflight_findings,
        provider=settings.compute_provider,
        allow_egress=False,
        hf_home=settings.hf_home,
        shared_cache=settings.training_hf_cache_volume,
        model_ref=base_model.hf_id if base_model is not None else None,
        local_path=base_model.local_path if base_model is not None else None,
    )
    return [
        PreflightIssue(
            code=finding.code,
            severity=finding.severity,
            message=finding.message,
            field=finding.field,
            detail=finding.detail,
        )
        for finding in findings
    ]


def removed_field_issue(
    template_key: str, requested: dict[str, Any] | None
) -> PreflightIssue | None:
    """Tells what changed if the request has fields removed from the template.

    Configs and copies of old jobs carry these fields; the template drops them
    when reading. Dropping them silently would hide the behaviour the user
    thought they chose: the old default was DPO without a reference, now it
    runs with a reference.
    """
    if template_key != "llm-orpo-lora" or not requested:
        return None
    from app.templates.llm_orpo_lora import REMOVED_FIELDS

    present = [field for field in REMOVED_FIELDS if field in requested]
    if not present:
        return None
    changes_behaviour = requested.get("method") == "dpo" and bool(requested.get("reference_free"))
    return PreflightIssue(
        code="preference_fields_removed",
        severity="warning" if changes_behaviour else "info",
        message="These fields were removed in TRL 1.x and were ignored. "
        + " ".join(f"{field}: {REMOVED_FIELDS[field]}" for field in present),
        field=present[0],
        detail={
            "fields": present,
            "summary": ", ".join(present),
            "reference_free_dpo": changes_behaviour,
        },
    )


async def _memory_budget_issue(
    session: AsyncSession, estimate_mb: float | int | None, device_index: int | None = None
) -> PreflightIssue | None:
    """With multiple slots: does the job never fit the memory budget, does it fit now.

    The runner makes the same decision at start (services/admission); preflight
    says it in advance. With a single slot (ledger off) it is silent. With
    several cards, the budget of the requested card (Automatic: the card with
    the most free room).
    """
    from app.services import admission

    if not admission.enabled() or not estimate_mb:
        return None
    budget = await admission.snapshot(session, device_index=device_index)
    # On a discrete GPU the budget is the usable part of the card; the VRAM
    # check already reports an estimate that does not fit it as an error.
    if float(estimate_mb) > budget.budget_mb:
        if not budget.unified_memory:
            return None
        return PreflightIssue(
            code="memory_budget_too_small",
            severity="error",
            message=(
                f"Estimated memory {float(estimate_mb):.0f} MB; the machine's job budget is "
                f"{budget.budget_mb} MB (after the operating system and platform share). "
                "Choose a smaller model, quantization or sequence length."
            ),
            detail={"estimate_mb": round(float(estimate_mb)), "budget_mb": budget.budget_mb},
        )
    need = min(admission.reservation_mb(estimate_mb), budget.budget_mb)
    if need > budget.free_mb:
        return PreflightIssue(
            code="memory_wait",
            severity="info",
            message=(
                f"This job will reserve ~{need} MB; {max(0, budget.free_mb)} MB of the budget "
                f"is free right now (running jobs {budget.held_mb} MB, sessions "
                f"{budget.sessions_mb} MB). It waits in the queue and starts on its own "
                "when room frees up."
            ),
            detail={
                "need_mb": need,
                "free_mb": max(0, budget.free_mb),
                "held_mb": budget.held_mb,
                "sessions_mb": budget.sessions_mb,
                "budget_mb": budget.budget_mb,
            },
        )
    return None


async def preflight(session: AsyncSession, payload: PreflightRequest) -> PreflightResult:
    """All checks before training (Section 8.1).

    A configuration that exceeds capacity is NOT queued; concrete suggestions
    are produced.
    """

    issues: list[PreflightIssue] = []
    spec = get_template(payload.template_key)
    # The node that will take the job. Fix patches and the duration estimate are
    # built for it; if unknown, nothing is blocked on a guess.
    node = await _current_node(session)
    if payload.device_index is not None:
        # On a machine with several GPUs the selected card must be on this machine.
        try:
            gpu_devices.validate_request(node, payload.device_index)
        except ValidationError as exc:
            issues.append(
                PreflightIssue(
                    code="gpu_device_unknown",
                    severity="error",
                    message=exc.message,
                    field="device_index",
                    detail=exc.detail,
                )
            )
    # Fields not sent get the node default shown by `/templates`.
    config = spec.parse_config(training_defaults.fill_hardware_defaults(spec, payload.config, node))
    resolved = config.model_dump()
    config_fields = set(spec.config_model.model_fields)
    # `auto` quantization (LLM templates): the candidate is bf16 LoRA; it becomes
    # final once the base model and the memory estimate are known. The backend
    # decision, validation and job record see the concrete value; `auto` is
    # written nowhere.
    auto_quantization = resolved.get("quantization") == training_defaults.AUTO_QUANTIZATION
    auto_reason: str | None = None
    if auto_quantization:
        resolved["quantization"] = training_defaults.UNQUANTIZED
    # In a job starting from a previous version the adapter settings come from the
    # source; the VRAM estimate and the job record see the values that will really run.
    adapter_changes: dict[str, dict[str, Any]] = {}
    if payload.init_from_model_version_id is not None:
        source_config = await source_adapter_config(session, payload.init_from_model_version_id)
        if source_config:
            adapter_changes = adopt_source_adapter(
                resolved,
                source_config,
                config_fields=config_fields,
                requested=set(payload.config or {}),
            )
    # Training backend (Hugging Face / Unsloth). Once the base model is known it is
    # decided again by its architecture; this decision is written to the job record.
    backend_decision = training_backend.decide(
        template_key=spec.key, config=resolved, node=node, family=None
    )

    # --- Is the template a training template --------------------------------
    if spec.key in NON_TRAINING_TEMPLATES:
        issues.append(
            PreflightIssue(
                code="template_not_trainable",
                severity="error",
                message=NON_TRAINING_TEMPLATES[spec.key],
                detail={"template_key": spec.key},
            )
        )

    # --- Quota -------------------------------------------------------------
    # The quota used to be checked only when the job was CREATED: preflight said
    # "can be queued" and then POST returned 409 `quota_exceeded` (BUG-11). The
    # single source is `quotas.assert_within`; here it is shown as an error.
    quota_issue = await _quota_issue(session, payload.project_id)
    if quota_issue is not None:
        issues.append(quota_issue)

    # --- Dataset ----------------------------------------------------------
    row_count = 0
    if payload.dataset_version_id is not None:
        version, dataset = await _load_dataset_version(session, payload.dataset_version_id)
        row_count = train_row_count(version)
        resolve_dataset_format(spec, payload.config, resolved, dataset.dataset_format)
        early_stop_issue = early_stopping_issue(resolved, version)
        if early_stop_issue is not None:
            issues.append(early_stop_issue)
        if version.status != str(DatasetVersionStatus.READY):
            issues.append(
                PreflightIssue(
                    code="dataset_not_ready",
                    severity="error",
                    message=(
                        f"The dataset version is in the '{version.status}' state. "
                        "Validation has to finish first."
                    ),
                    field="dataset_version_id",
                    detail={"status": str(version.status)},
                )
            )
        if spec.accepted_formats and dataset.dataset_format not in {
            str(f) for f in spec.accepted_formats
        }:
            issues.append(
                PreflightIssue(
                    code="format_mismatch",
                    severity="error",
                    message=(
                        f"The '{spec.key}' template does not accept the "
                        f"'{dataset.dataset_format}' format. Accepted: "
                        f"{', '.join(str(f) for f in spec.accepted_formats)}"
                    ),
                    field="dataset_version_id",
                    detail={
                        "template_key": spec.key,
                        "dataset_format": str(dataset.dataset_format),
                        "accepted_formats": [str(f) for f in spec.accepted_formats],
                    },
                )
            )
        # If the template also carries the format in the config (SFT:
        # instruction/messages/sharegpt) the two must match. The training script
        # reads rows according to the format in the config; if a "messages"
        # dataset kept the default "instruction", every row would be parsed wrong.
        format_options = training_defaults.enum_options(spec.config_model, "dataset_format")
        configured_format = resolved.get("dataset_format")
        if (
            "dataset_format" in config_fields
            and dataset.dataset_format in format_options
            and configured_format != dataset.dataset_format
        ):
            issues.append(
                PreflightIssue(
                    code="dataset_format_config_mismatch",
                    severity="error",
                    message=(
                        f"The dataset is in the '{dataset.dataset_format}' format but the "
                        f"configuration says '{configured_format}'; training would read the "
                        "rows incorrectly."
                    ),
                    field="dataset_format",
                    detail={
                        "dataset_format": str(dataset.dataset_format),
                        "configured_format": str(configured_format),
                    },
                    fix={"dataset_format": dataset.dataset_format},
                )
            )
        if dataset.modality != str(spec.modality):
            issues.append(
                PreflightIssue(
                    code="modality_mismatch",
                    severity="error",
                    message=(
                        f"The dataset modality is '{dataset.modality}', but the template "
                        f"expects '{spec.modality}'."
                    ),
                    field="dataset_version_id",
                    detail={
                        "dataset_modality": str(dataset.modality),
                        "template_modality": str(spec.modality),
                    },
                )
            )
        if "instruction_mix_dataset_version_id" in config_fields:
            from app.services import instruction_mix

            issues.extend(
                await instruction_mix.preflight_issues(
                    session,
                    project_id=payload.project_id,
                    config=resolved,
                    main_version_id=version.id,
                    domain_train_rows=row_count,
                )
            )
        multi_rows = dataset_facts.multi_label_rows(version)
        if (
            multi_rows
            and "problem_type" in config_fields
            and resolved.get("problem_type") == "single_label"
        ):
            # The training script uses the list as a dict key on the single-label
            # path and crashes with a KeyError; this is said before queueing.
            issues.append(
                PreflightIssue(
                    code="multi_label_data",
                    severity="error",
                    message=(
                        f"The dataset is multi-label: in {multi_rows} rows the label is a list. "
                        "Single-label training (problem_type = single_label) cannot read "
                        "these rows; choose 'multi_label'."
                    ),
                    field="problem_type",
                    detail={"multi_label_rows": multi_rows},
                    fix={"problem_type": "multi_label"},
                )
            )
        leakage = (version.stats_json or {}).get("leakage") or {}
        if int(leakage.get("pair_count", 0)) > 0:
            issues.append(
                PreflightIssue(
                    code="split_leakage",
                    severity="warning",
                    message=(
                        f"{leakage['pair_count']} near-duplicate train/eval pairs found; "
                        "evaluation results may be optimistic."
                    ),
                    detail={
                        "pair_count": int(leakage["pair_count"]),
                        "leaked_eval_ratio": leakage.get("leaked_eval_ratio"),
                    },
                )
            )
    elif spec.key != "evaluation-only":
        issues.append(
            PreflightIssue(
                code="dataset_required",
                severity="error",
                message="Select a dataset version for this template.",
                field="dataset_version_id",
            )
        )

    # --- Base model and VRAM ---------------------------------------------
    vram_payload: dict[str, Any] = {}
    if spec.requires_base_model:
        if payload.base_model_id is None:
            issues.append(
                PreflightIssue(
                    code="base_model_required",
                    severity="error",
                    message="Select a base model for this template.",
                    field="base_model_id",
                )
            )
        else:
            base_model = await _load_base_model(session, payload.base_model_id)
            issues.extend(model_template_issues(spec, base_model))
            if auto_quantization:
                resolved["quantization"], auto_reason = training_defaults.auto_quantization_start(
                    [str(q) for q in (base_model.supported_quantizations or [])], node
                )
            backend_decision = training_backend.decide(
                template_key=spec.key, config=resolved, node=node, family=base_model.family
            )
            # Fields left empty (lora_dropout) get the value of the backend that
            # will run; the VRAM estimate and job record see the concrete value.
            training_backend.fill_backend_defaults(resolved, backend_decision.backend)
            # If the template offers no quantization CHOICE (encoder fine-tuning,
            # tabular, vision) there is nothing to validate either. Previously
            # "none" was put here as a default and preflight gave an ERROR on
            # models whose catalog says `none-bf16`: the same template worked or
            # not depending on the selected BERT.
            offers_choice = "quantization" in spec.config_model.model_fields
            quantization = str(resolved.get("quantization", ""))
            supported = [str(q) for q in (base_model.supported_quantizations or [])]
            if offers_choice and supported and not _quantization_allowed(quantization, supported):
                issues.append(
                    PreflightIssue(
                        code="quantization_unsupported",
                        severity="error",
                        message=(
                            f"'{quantization}' is not supported for "
                            f"'{base_model.display_name}'. Supported: {', '.join(supported)}"
                        ),
                        field="quantization",
                        detail={
                            "model_name": base_model.display_name,
                            "quantization": quantization,
                            "supported": supported,
                        },
                        fix=training_defaults.quantization_fix(
                            template_options=training_defaults.enum_options(
                                spec.config_model, "quantization"
                            ),
                            supported=supported,
                            node=node,
                            config=resolved,
                        ),
                    )
                )
            if base_model.requires_hf_token and not await hf_token_configured():
                issues.append(
                    PreflightIssue(
                        code="hf_token_missing",
                        severity="error",
                        message=(
                            f"'{base_model.display_name}' is a gated HF repository and no "
                            "Hugging Face token is set; add one under Settings > "
                            "Credentials."
                        ),
                        field="base_model_id",
                        detail={"model_name": base_model.display_name},
                    )
                )
            elif base_model.requires_hf_token and base_model.hf_id and not base_model.local_path:
                # There is a token but it may not have access to this repo (e.g.
                # Meta's approval): the job must not get queued and fail at download.
                denied = await hf_import.gated_access_error(base_model.hf_id, await get_hf_token())
                if denied is not None:
                    issues.append(
                        PreflightIssue(
                            code="gated_repo_access_denied",
                            severity="error",
                            message=str(denied),
                            field="base_model_id",
                            detail={
                                "model_name": base_model.display_name,
                                "url": f"https://huggingface.co/{base_model.hf_id}",
                            },
                        )
                    )
            # Verification is tied to a GPU. The seed records were written for an
            # RTX 4060; saying "verified" on another machine would sell unmeasured
            # confidence, so which GPU it was is stated.
            current_gpu = node.gpu_model if node else None

            # bitsandbytes depends on CUDA. The capacity calculator already said
            # so, but TRAINING preflight did not check: on Apple Silicon the
            # default configuration (4bit-nf4 + paged_adamw_8bit) was queued and
            # failed with `PackageNotFoundError` while loading the model. The
            # block is set up here.
            bnb_fields = _needs_bitsandbytes(resolved)
            if bnb_fields and node is not None and node.backend not in {"cuda", "rocm"}:
                bnb_fix = training_defaults.bitsandbytes_fix(bnb_fields, supported)
                issues.append(
                    PreflightIssue(
                        code="bitsandbytes_unavailable",
                        severity="error",
                        message=(
                            f"bitsandbytes depends on CUDA kernels; this machine has the "
                            f"'{node.backend}' backend. "
                            + (
                                "Choose quantization='none' and optim='adamw_torch' (bf16 LoRA)."
                                if bnb_fix is not None
                                else "This model is only catalogued for 4-bit/8-bit; "
                                "choose a smaller model that runs without quantization."
                            )
                        ),
                        field=bnb_fields[0],
                        # `variant`: the UI reads from here which of the two
                        # sentences to build (patch exists / model only 4-8 bit).
                        detail={
                            "backend": node.backend,
                            "fields": bnb_fields,
                            "variant": "fixable" if bnb_fix is not None else "quantized_only",
                        },
                        fix=bnb_fix,
                    )
                )

            verified_on = base_model.verified_gpu_model
            if not base_model.is_verified_on_this_gpu:
                issues.append(
                    PreflightIssue(
                        code="model_not_verified",
                        severity="warning",
                        message=(
                            "This model has not been verified on any GPU; "
                            "the estimate is less certain."
                        ),
                        field="base_model_id",
                    )
                )
            elif current_gpu and verified_on and verified_on != current_gpu:
                issues.append(
                    PreflightIssue(
                        code="model_verified_on_other_gpu",
                        severity="warning",
                        message=(
                            f"This model was verified on {verified_on}; "
                            f"this machine has {current_gpu}. The estimate is less certain."
                        ),
                        field="base_model_id",
                        detail={"verified_on": verified_on, "current": current_gpu},
                    )
                )

            # In full fine-tuning (encoder templates without LoRA) EVERY parameter
            # has a gradient and optimizer state. `full_finetune` used to not be
            # passed; the LoRA formula produced a tiny number for q/v (MiniLM:
            # gradient 0.3 MB, really ~90 MB) and the 800 MB fixed overhead hid
            # the error on small models (BUG-2). These templates have no optimizer
            # choice: the Trainer default AdamW (fp32 state).
            full_finetune = _is_full_finetune(config)
            # Memory held by open inference sessions is not left for training. With
            # several cards the capacity is the job's card (Automatic: the best card).
            (
                capacity_mb,
                capacity_source,
                reserved_mb,
                reserving_sessions,
                capacity_device,
            ) = await _device_capacity(session, node, payload.device_index)
            if reserved_mb:
                capacity_mb = max(0, capacity_mb - reserved_mb)
                issues.append(
                    PreflightIssue(
                        code="inference_sessions_reserve_memory",
                        severity="info",
                        message=(
                            f"{reserving_sessions} open inference sessions hold ~{reserved_mb} "
                            "MB of memory; the estimate was compared with the remaining "
                            f"{capacity_mb} MB."
                        ),
                        detail={
                            "reserved_mb": reserved_mb,
                            "sessions": reserving_sessions,
                            "capacity_mb": capacity_mb,
                        },
                    )
                )
            shape = model_shape(base_model)
            unified_memory = bool(getattr(node, "unified_memory", False))
            vram_kwargs: dict[str, Any] = {
                "shape": shape,
                "quantization": quantization,
                "lora_r": int(resolved.get("lora_r", 16)),
                "target_modules": _config_target_modules(config),
                "batch_size": int(resolved.get("per_device_batch_size", 1)),
                "seq_len": int(resolved.get("max_seq_length", 512)),
                "gradient_checkpointing": bool(resolved.get("gradient_checkpointing", True)),
                "optim": str(
                    resolved.get("optim", "adamw_torch" if full_finetune else "paged_adamw_8bit")
                ),
                "capacity_mb": capacity_mb,
                "profile": base_model.vram_profile_json or {},
                "full_finetune": full_finetune,
                # Logits of vocabulary size exist only in models that GENERATE
                # text/speech; an encoder's head is as large as the class
                # count.
                "vocab_logits": spec.produces_causal_lm or spec.task_type == TaskType.ASR,
                # Measured peak values are separated by backend: an Unsloth
                # measurement does not calibrate the Hugging Face estimate (and vice versa).
                "backend": backend_decision.backend,
                # Outside CUDA training is fp32 (training/common/device.py).
                "device": str(getattr(node, "backend", "") or "cuda"),
                # Images and audio have no `max_seq_length`: positions come from
                # patches, audio duration and label length.
                "activation": activation_shape(
                    str(spec.task_type),
                    resolved,
                    seq_len=int(resolved.get("max_seq_length", 512)),
                    causal_lm=spec.produces_causal_lm,
                ),
                # On unified memory the share Unsloth offloads to the host is in the same pool.
                "unified_memory": unified_memory,
                # In SFT and CPT the HF path uses a chunked loss: the logit tensor is
                # one chunk (unless lm_head is trained by the adapter).
                "chunked_logits": spec.key in CHUNKED_LOSS_TEMPLATES
                and backend_decision.backend == "hf"
                and not _adapts_lm_head(config),
                # On the HF path the host RAM of language model LoRA is estimated too:
                # on a desktop the automatic job limit can drop below the need.
                "hf_host_ram": spec.produces_causal_lm
                and backend_decision.backend == "hf"
                and not full_finetune,
                # With Unsloth, dropout turns off the fused LoRA kernels.
                "lora_dropout": (
                    float(resolved["lora_dropout"])
                    if isinstance(resolved.get("lora_dropout"), int | float)
                    else None
                ),
            }
            estimate = estimate_vram(**vram_kwargs)
            if auto_quantization:
                bf16_estimate_mb = round(estimate.total_mb) if auto_reason is None else None
                if auto_reason is None:
                    quantization, auto_reason = training_defaults.auto_quantization_finish(
                        estimate.zone, supported
                    )
                    if quantization != vram_kwargs["quantization"]:
                        resolved["quantization"] = quantization
                        estimate = estimate_vram(**{**vram_kwargs, "quantization": quantization})
                issues.append(
                    PreflightIssue(
                        code="quantization_auto",
                        severity="info",
                        message=training_defaults.auto_quantization_message(
                            auto_reason,
                            quantization,
                            model_name=base_model.display_name,
                            estimate_mb=bf16_estimate_mb,
                            capacity_mb=capacity_mb,
                        ),
                        field="quantization",
                        detail={
                            "variant": auto_reason,
                            "quantization": quantization,
                            "estimate_mb": bf16_estimate_mb,
                            "capacity_mb": capacity_mb,
                            "model_name": base_model.display_name,
                        },
                    )
                )
            # The suggestion engine knows neither the hardware nor the template; the
            # applicable ones are filtered here ("switch to 4-bit" is not suggested on MPS).
            estimate.suggestions = training_defaults.usable_suggestions(
                estimate.suggestions,
                config_fields=config_fields,
                node=node,
                supported_quantizations=supported,
            )
            # Each suggestion carries its own config patch (`fix`): the "Uygula"
            # (apply) in the indicator sets batch to 1 and raises accumulation by
            # the same ratio. Previously only `field`/`value` was applied; the
            # effective batch shrank silently.
            for suggestion in estimate.suggestions:
                patch = training_defaults.suggestion_fix([suggestion], resolved, config_fields)
                if patch is not None:
                    suggestion["fix"] = patch
            vram_payload = estimate.to_dict()
            vram_payload["capacity_source"] = capacity_source
            # With several cards, which card the capacity comes from.
            if gpu_devices.is_multi_gpu(node):
                vram_payload["device_index"] = capacity_device
            vram_payload["reserved_by_sessions_mb"] = reserved_mb
            vram_payload["full_finetune"] = full_finetune
            vram_fix = training_defaults.suggestion_fix(
                estimate.suggestions, resolved, config_fields
            )

            if estimate.zone == "red":
                issues.append(
                    PreflightIssue(
                        code="vram_exceeded",
                        severity="error",
                        message=(
                            f"Estimated VRAM is {estimate.total_mb:.0f} MB against a capacity of "
                            f"{estimate.capacity_mb} MB. This configuration cannot be queued."
                        ),
                        detail={
                            "suggestions": estimate.suggestions,
                            "estimate_mb": round(estimate.total_mb),
                            "capacity_mb": estimate.capacity_mb,
                        },
                        fix=vram_fix,
                    )
                )
            elif estimate.zone == "yellow":
                issues.append(
                    PreflightIssue(
                        code="vram_tight",
                        severity="warning",
                        message=(
                            f"Estimated VRAM is {estimate.utilization * 100:.0f}% of capacity. "
                            "This is tight: there is a risk of OOM, but you can continue."
                        ),
                        detail={
                            "suggestions": estimate.suggestions,
                            "estimate_mb": round(estimate.total_mb),
                            "capacity_mb": estimate.capacity_mb,
                            "utilization_fraction": round(estimate.utilization, 4),
                        },
                        fix=vram_fix,
                    )
                )
            soft_limit = int(resolved.get("max_vram_mb", settings.gpu_vram_total_mb))
            if estimate.total_mb > soft_limit:
                issues.append(
                    PreflightIssue(
                        code="soft_vram_limit_exceeded",
                        severity="warning",
                        message=(
                            f"The estimate is above the max_vram_mb limit you set "
                            f"({soft_limit} MB)."
                        ),
                        field="max_vram_mb",
                        detail={
                            "estimate_mb": round(estimate.total_mb),
                            "soft_limit_mb": soft_limit,
                        },
                    )
                )
            seq_len = int(resolved.get("max_seq_length", 512))
            if not unified_memory:
                host_issue = await host_ram_issue(
                    estimate,
                    shape=shape,
                    batch_size=int(resolved.get("per_device_batch_size", 1)),
                    seq_len=seq_len,
                    config_fields=config_fields,
                )
                if host_issue is not None:
                    issues.append(host_issue)
            if spec.produces_causal_lm and "max_seq_length" in resolved:
                context_issue = context_length_issue(
                    shape, seq_len=seq_len, config_fields=config_fields
                )
                if context_issue is not None:
                    issues.append(context_issue)
            elif spec.modality == Modality.TEXT and "max_seq_length" in resolved:
                positions_issue = encoder_positions_issue(
                    base_model, seq_len=seq_len, config_fields=config_fields
                )
                if positions_issue is not None:
                    issues.append(positions_issue)

    # --- Starting from a previous version's weights ----------------------
    # The same check runs at job creation with specific error codes; preflight
    # shows the same result BEFORE the click (BUG-10: the field used to not be
    # read at all).
    if payload.init_from_model_version_id is not None:
        try:
            await resolve_init_from_version(
                session,
                payload.init_from_model_version_id,
                project_id=payload.project_id,
                template_key=spec.key,
                base_model_id=payload.base_model_id,
            )
        except (ValidationError, NotFoundError, ConflictError, ForbiddenError) as error:
            issues.append(
                PreflightIssue(
                    code=error.code or "init_from_invalid",
                    severity="error",
                    message=str(error),
                    field="init_from_model_version_id",
                    detail=dict(error.detail or {}),
                )
            )
        else:
            if adapter_changes:
                summary = ", ".join(
                    f"{field} {change['requested']} -> {change['used']}"
                    for field, change in adapter_changes.items()
                )
                issues.append(
                    PreflightIssue(
                        code="init_from_adapter_settings",
                        severity="info",
                        message=(
                            "The previous version's adapter is loaded with its own settings; "
                            f"these fields were taken from the source: {summary}."
                        ),
                        field="init_from_model_version_id",
                        detail={"summary": summary, "fields": adapter_changes},
                    )
                )

    removed_issue = removed_field_issue(spec.key, payload.config)
    if removed_issue is not None:
        issues.append(removed_issue)

    issues.extend(await egress_preflight_issues(session, payload.base_model_id))
    issues.extend(
        PreflightIssue(
            code=finding.code,
            severity=finding.severity,
            message=finding.message,
            field=finding.field,
            detail=finding.detail,
            fix=finding.fix,
        )
        for finding in backend_decision.findings
    )

    # --- Modality gate -----------------------------------------------------
    if spec.modality not in ENABLED_MODALITIES:
        issues.append(
            PreflightIssue(
                code="modality_disabled",
                severity="error",
                message=f"The '{spec.modality}' modality is disabled in this release.",
                detail={"modality": str(spec.modality)},
            )
        )

    # --- Disk threshold ----------------------------------------------------
    disk = await disk_status(session)
    if disk.over_threshold:
        issues.append(
            PreflightIssue(
                code="disk_threshold_exceeded",
                severity="error",
                message=(
                    f"Disk usage is {disk.used_percent:.1f}% against a threshold of "
                    f"{disk.threshold_percent}%. New jobs are not queued. "
                    "Clean up old checkpoints."
                ),
                detail={
                    "used_percent": round(float(disk.used_percent), 1),
                    "threshold_percent": disk.threshold_percent,
                },
            )
        )

    # --- Queue status ------------------------------------------------------
    active = int(
        (
            await session.execute(
                select(func.count(TrainingJob.id)).where(
                    TrainingJob.status.in_(
                        [JobStatus.QUEUED, JobStatus.PREPARING, JobStatus.RUNNING]
                    )
                )
            )
        ).scalar_one()
    )
    concurrency = settings.gpu_worker_max_jobs
    if active:
        issues.append(
            PreflightIssue(
                code="queue_not_empty",
                severity="info",
                message=(
                    f"Jobs in the queue: {active}. GPU concurrency is 1; "
                    "this job will wait its turn."
                    if concurrency == 1
                    else f"Jobs in the queue: {active}. GPU concurrency is {concurrency}; this "
                    "job runs beside them if it fits the memory budget, otherwise it starts "
                    "when a job finishes."
                ),
                detail={
                    "active": active,
                    "gpu_concurrency": concurrency,
                    **({"variant": "parallel"} if concurrency > 1 else {}),
                },
            )
        )
    memory_issue = await _memory_budget_issue(
        session, vram_payload.get("total_mb"), payload.device_index
    )
    if memory_issue is not None:
        issues.append(memory_issue)

    total_steps = None
    if row_count:
        effective_batch = int(resolved.get("per_device_batch_size", 1)) * int(
            resolved.get("gradient_accumulation_steps", 1)
        )
        total_steps = estimate_total_steps(
            row_count=row_count,
            num_epochs=float(resolved.get("num_epochs", 1.0)),
            effective_batch=effective_batch,
            max_steps=resolved.get("max_steps"),
        )

    # If no base model is selected, the backend decision is the initial decision.
    training_backend.fill_backend_defaults(resolved, backend_decision.backend)
    duration = await estimate_duration(
        session,
        template_key=spec.key,
        base_model_id=payload.base_model_id,
        total_steps=total_steps,
        config=resolved,
        node=node,
    )
    limit_issue = time_limit_issue(duration)
    if limit_issue is not None:
        issues.append(limit_issue)

    has_error = any(i.severity == "error" for i in issues)
    return PreflightResult(
        ok=not has_error,
        can_queue=not has_error,
        vram=vram_payload,
        disk=disk.to_dict(),
        issues=issues,
        resolved_config=resolved,
        requires_tokenization_preview=spec.requires_tokenization_preview,
        estimated_total_steps=total_steps,
        duration_estimate=duration,
        training_backend=(
            backend_decision.to_dict() if training_backend.offers_choice(spec.key) else {}
        ),
        hardware=(
            {
                "backend": str(node.backend or ""),
                "gpu_model": node.gpu_model,
                "supports_bitsandbytes": nodes.supports_bitsandbytes(node),
            }
            if node is not None
            else {}
        ),
    )


async def create_job(
    session: AsyncSession, payload: JobCreate, *, user_id: uuid.UUID
) -> TrainingJob:
    spec = get_template(payload.template_key)

    if spec.key in NON_TRAINING_TEMPLATES:
        raise ValidationError(
            NON_TRAINING_TEMPLATES[spec.key],
            code="template_not_trainable",
            detail={"template_key": spec.key},
        )

    if spec.requires_tokenization_preview and not payload.tokenization_preview_fingerprint:
        raise PreconditionError(
            (
                "For this template the job cannot be queued until the tokenization "
                "and label-mask preview is approved."
            ),
            code="tokenization_preview_required",
        )

    # Quota AT JOB CREATION: cutting off a job already in the queue would waste
    # the GPU hours spent.
    from app.services import quotas

    await quotas.assert_within(session, payload.project_id)

    # Early stopping needs a validation split. Leaving this to the container
    # would make the user wait for a job that gets queued and fails: the split
    # counts are already written in the dataset version. Preflight shows the
    # same rule via `early_stopping_issue`; here it is rejected with a specific
    # code (422) so the client can tell the reason apart from the generic
    # `preflight_failed`.
    if int(payload.config.get("early_stopping_patience") or 0) and payload.dataset_version_id:
        dataset_version = (
            await session.execute(
                select(DatasetVersion).where(DatasetVersion.id == payload.dataset_version_id)
            )
        ).scalar_one_or_none()
        if dataset_version is not None and not validation_row_count(dataset_version):
            counts = ((dataset_version.stats_json or {}).get("split") or {}).get("counts") or {}
            raise ValidationError(
                EARLY_STOPPING_WITHOUT_VALIDATION,
                code="early_stopping_without_validation",
                detail={"counts": counts},
            )

    # Starting from a previous version's weights (SFT -> DPO).
    # It cannot be requested AT THE SAME TIME as resuming: one restores the
    # training state, the other starts from scratch. Accepting both would
    # leave it to the container to decide which wins. Checked BEFORE preflight
    # so the client gets the specific code instead of the generic `preflight_failed`.
    if payload.init_from_model_version_id is not None:
        if payload.resume_from_checkpoint_id is not None:
            raise ValidationError(
                "A job cannot both resume from a checkpoint and start from another "
                "version's weights; choose one.",
                code="resume_and_init_from_conflict",
            )
        await resolve_init_from_version(
            session,
            payload.init_from_model_version_id,
            project_id=payload.project_id,
            template_key=spec.key,
            base_model_id=payload.base_model_id,
        )

    result = await preflight(
        session,
        PreflightRequest(
            project_id=payload.project_id,
            template_key=payload.template_key,
            config=payload.config,
            dataset_version_id=payload.dataset_version_id,
            base_model_id=payload.base_model_id,
            device_index=payload.device_index,
            # Adapter settings are taken from the source version; the job record and
            # the VRAM estimate see the values that will really run (same as preflight).
            init_from_model_version_id=payload.init_from_model_version_id,
        ),
    )
    if not result.can_queue:
        errors = [i for i in result.issues if i.severity == "error"]
        if any(i.code == "disk_threshold_exceeded" for i in errors):
            from app.services import webhooks

            # The process that rejects the job measures the disk at the RIGHT place
            # (the disk where the data lives). The GC measurement of a worker running
            # on the host may look at another disk; an alarm tied only to it would
            # never fire.
            await webhooks.notify_disk_state(result.disk or {})
            raise ResourceExhaustedError(
                errors[0].message,
                code="disk_threshold_exceeded",
                detail={"disk": result.disk},
            )
        raise PreconditionError(
            "The configuration did not pass the preflight check; the job was not queued.",
            code="preflight_failed",
            detail={
                "issues": [i.model_dump() for i in errors],
                "vram": result.vram,
            },
        )

    fine_tuned_model_id: uuid.UUID | None = None
    if payload.fine_tuned_model_name:
        fine_tuned_model_id = await _get_or_create_model(
            session,
            project_id=payload.project_id,
            name=payload.fine_tuned_model_name,
            base_model_id=payload.base_model_id,
            task_type=str(spec.task_type),
            modality=str(spec.modality),
            user_id=user_id,
        )

    # The tokenization preview is verified ON THE SERVER (BUG-5): the fingerprint
    # must come from a preview the server produced for this dataset + base model
    # + render settings. Previously any string ("bogus") was accepted; the
    # "required preview" existed only on the client side.
    if spec.requires_tokenization_preview:
        from app.services.tokenization import assert_preview_fingerprint

        assert_preview_fingerprint(
            str(payload.tokenization_preview_fingerprint),
            template_key=spec.key,
            dataset_version_id=payload.dataset_version_id,
            base_model_id=payload.base_model_id,
            config=result.resolved_config,
        )

    # The checkpoint to resume from is validated AT CLICK TIME. This guard existed
    # on the "Devam ettir" (resume) path but not here: a checkpoint of a foreign
    # template was accepted with 201.
    if payload.resume_from_checkpoint_id is not None:
        await assert_resume_checkpoint_usable(
            session,
            payload.resume_from_checkpoint_id,
            project_id=payload.project_id,
            template_key=spec.key,
            base_model_id=payload.base_model_id,
        )

    provider_kind = settings.compute_provider
    is_mock = provider_kind == "mock"

    job = TrainingJob(
        project_id=payload.project_id,
        name=payload.name,
        template_key=spec.key,
        template_version=spec.version,
        config_json=result.resolved_config,
        dataset_version_id=payload.dataset_version_id,
        base_model_id=payload.base_model_id,
        fine_tuned_model_id=fine_tuned_model_id,
        status=str(JobStatus.QUEUED),
        stage=str(TrainingStage.QUEUED),
        priority=payload.priority,
        queued_at=utcnow(),
        estimated_vram_mb=int(result.vram.get("total_mb", 0)) or None,
        vram_estimate_json=result.vram,
        provider_kind=provider_kind,
        is_mock=is_mock,
        tags=list(payload.tags),
        resume_from_checkpoint_id=payload.resume_from_checkpoint_id,
        init_from_model_version_id=payload.init_from_model_version_id,
        # Preflight's decision; the runner picks the image from here (Unsloth or HF).
        training_backend=result.training_backend.get("backend") or None,
        requested_device_index=payload.device_index,
        created_by_id=user_id,
    )
    session.add(job)
    await session.flush()

    session.add(
        JobEvent(
            job_id=job.id,
            ts=utcnow(),
            type="status",
            payload_json={
                "status": str(JobStatus.QUEUED),
                "training_backend": result.training_backend or None,
                "estimated_total_steps": result.estimated_total_steps,
                "vram": result.vram,
                "tokenization_preview_fingerprint": payload.tokenization_preview_fingerprint,
            },
        )
    )
    await session.flush()
    log.info("training_job.created", job_id=str(job.id), template=spec.key, mock=is_mock)
    return job


async def _get_or_create_model(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    name: str,
    base_model_id: uuid.UUID | None,
    task_type: str,
    modality: str,
    user_id: uuid.UUID,
) -> uuid.UUID:
    existing = (
        await session.execute(
            select(FineTunedModel).where(
                FineTunedModel.project_id == project_id, FineTunedModel.name == name
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing.id
    model = FineTunedModel(
        project_id=project_id,
        name=name,
        base_model_id=base_model_id,
        task_type=task_type,
        modality=modality,
        created_by_id=user_id,
    )
    session.add(model)
    await session.flush()
    return model.id


async def get_job(session: AsyncSession, job_id: uuid.UUID) -> TrainingJob:
    job = (
        await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
    ).scalar_one_or_none()
    if job is None:
        raise NotFoundError("Training job not found.")
    return job


async def latest_run(session: AsyncSession, job_id: uuid.UUID) -> TrainingRun | None:
    return (
        await session.execute(
            select(TrainingRun)
            .where(TrainingRun.job_id == job_id)
            .order_by(TrainingRun.created_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()


async def queue_position(session: AsyncSession, job: TrainingJob) -> int | None:
    """Position in the queue: same rule as the score arq uses (queue.priority_time).

    Score is `enqueue time - (1000 - priority) hours`; a smaller score runs first.
    """
    from sqlalchemy import literal_column

    from app.services.queue import PRIORITY_MAX, priority_time

    if job.status != str(JobStatus.QUEUED):
        return None
    own = priority_time(int(job.priority), now=job.queued_at or utcnow())
    score = TrainingJob.queued_at - (PRIORITY_MAX - TrainingJob.priority) * literal_column(
        "interval '1 hour'"
    )
    ahead = int(
        (
            await session.execute(
                select(func.count(TrainingJob.id)).where(
                    TrainingJob.status == JobStatus.QUEUED,
                    TrainingJob.id != job.id,
                    score < own,
                )
            )
        ).scalar_one()
    )
    return ahead + 1


async def request_cancel(
    session: AsyncSession, job: TrainingJob, *, reason: str | None
) -> TrainingJob:
    if job_state.is_terminal(job.status):
        raise ConflictError(
            f"The job is already '{job.status}'; it cannot be cancelled.", code="job_terminal"
        )
    job.cancel_requested_at = utcnow()
    session.add(
        JobEvent(
            job_id=job.id,
            ts=utcnow(),
            type="status",
            payload_json={"cancel_requested": True, "reason": reason},
        )
    )
    # Cancel a job that has not started yet, or one whose runner is gone (lost
    # connection), directly. A disconnected job used to be neither cancelled (its
    # status did not change) nor deleted ("cancel it first"): it stayed forever
    # in the "Baglantisi kopan isler" (disconnected jobs) list. If the job is
    # still alive somewhere, its runner sees the cancel request and stops the
    # container.
    if job.status in {str(JobStatus.QUEUED), str(JobStatus.ORPHANED)}:
        orphaned = job.status == str(JobStatus.ORPHANED)
        job.status = str(job_state.assert_transition(job.status, JobStatus.CANCELLED))
        job.error_code = str(JobErrorCode.CANCELLED)
        job.error_message = (
            "Cancelled after the worker connection was lost."
            if orphaned
            else "Cancelled while queued."
        )
        job.finished_at = utcnow()
        await session.flush()
        if job.sweep_id is not None:
            from app.services import sweeps as sweep_service

            await sweep_service.refresh_status(session, job.sweep_id)
    await session.flush()
    return job


def _common_issues(issue_lists: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Preflight issues common to every trial (by code), as first seen."""
    if not issue_lists or any(not issues for issues in issue_lists):
        return []
    shared = set.intersection(*({issue["code"] for issue in issues} for issues in issue_lists))
    return [issue for issue in issue_lists[0] if issue["code"] in shared]


async def plan_sweep(session: AsyncSession, payload: Any) -> dict[str, Any]:
    """Returns the preflight result of each trial WITHOUT CREATING the sweep.

    Before pressing "Tarama baslat" (start sweep), the user sees which
    combination will be queued, which will be rejected and why, and the
    estimated VRAM/duration. The rules are the SAME as `create_job`'s preflight
    (the same `preflight` call); no record is written.
    """
    from app.services import sweeps as sweep_service
    from app.services.metric_semantics import lower_is_better

    spec = get_template(payload.template_key)
    not_trainable = NON_TRAINING_TEMPLATES.get(spec.key)
    if not_trainable:
        raise ValidationError(not_trainable, code="template_not_trainable")
    combinations = sweep_service.prepare(
        spec.key,
        payload.search_space,
        payload.base_config,
        strategy=payload.strategy,
        max_trials=payload.max_trials,
        seed=payload.seed,
    )
    metric_key = sweep_service.normalize_metric_key(spec.key, payload.metric_key)

    trials: list[dict[str, Any]] = []
    for overrides in combinations:
        config = {**payload.base_config, **overrides}
        issues: list[dict[str, Any]] = []
        vram: dict[str, Any] = {}
        duration: dict[str, Any] = {}
        try:
            result = await preflight(
                session,
                PreflightRequest(
                    project_id=payload.project_id,
                    template_key=spec.key,
                    config=config,
                    dataset_version_id=payload.dataset_version_id,
                    base_model_id=payload.base_model_id,
                ),
            )
        except ValidationError as error:
            # A cross-field rule (e.g. lora_alpha / lora_r) breaks on the
            # combination, not on a single value.
            issues.append(
                PreflightIssue(
                    code=error.code,
                    severity="error",
                    message=str(error),
                    detail=dict(error.detail or {}),
                ).model_dump()
            )
        else:
            issues = [issue.model_dump() for issue in result.issues if issue.severity == "error"]
            vram = result.vram or {}
            duration = result.duration_estimate or {}
            if spec.requires_tokenization_preview and payload.tokenization_preview_fingerprint:
                from app.services.tokenization import assert_preview_fingerprint

                try:
                    assert_preview_fingerprint(
                        payload.tokenization_preview_fingerprint,
                        template_key=spec.key,
                        dataset_version_id=payload.dataset_version_id,
                        base_model_id=payload.base_model_id,
                        config=result.resolved_config,
                    )
                except PreconditionError as error:
                    issues.append(
                        PreflightIssue(
                            code="tokenization_preview_invalid",
                            severity="error",
                            message=str(error),
                            detail=dict(error.detail or {}),
                        ).model_dump()
                    )
        trials.append(
            {
                "overrides": overrides,
                "can_queue": not issues,
                "issues": issues,
                "vram_mb": vram.get("total_mb"),
                "vram_capacity_mb": vram.get("capacity_mb"),
                "duration_seconds": duration.get("seconds_p50")
                if duration.get("measured")
                else None,
            }
        )

    viable = [trial for trial in trials if trial["can_queue"]]
    durations = [trial["duration_seconds"] for trial in viable if trial["duration_seconds"]]
    return {
        "requested": len(trials),
        "viable": len(viable),
        "trials": trials,
        "common_issues": _common_issues([trial["issues"] for trial in trials]),
        "metric_key": metric_key,
        "lower_is_better": lower_is_better(metric_key),
        "metric_options": sweep_service.metric_options(spec.key),
        "requires_tokenization_preview": spec.requires_tokenization_preview,
        # Duration is summed only from MEASURED trials; if any is unmeasured the
        # total counts as incomplete, it is not made up.
        "estimated_seconds": sum(durations) if durations else None,
        "estimated_trials": len(durations),
    }


async def create_sweep(
    session: AsyncSession,
    payload: Any,
    *,
    user_id: uuid.UUID,
) -> tuple[Any, list[Any]]:
    """Expands the search space into trials and sets each one up as a NORMAL job.

    Each trial goes through `create_job`: preflight, VRAM gate, disk threshold,
    tokenization preview. A combination rejected by preflight is not dropped
    silently; it is written to the sweep together with its reason. So the
    case "I asked for 8 trials, 5 are running" stays explainable.
    """
    from app.models.sweep import HyperparameterSweep
    from app.schemas.training import JobCreate
    from app.services import sweeps as sweep_service

    # Field names, values and fixed settings are validated FIRST: if the problem is
    # in the value itself, the sweep is not created at all and the field is named.
    combinations = sweep_service.prepare(
        payload.template_key,
        payload.search_space,
        payload.base_config,
        strategy=payload.strategy,
        max_trials=payload.max_trials,
        seed=payload.seed,
    )
    metric_key = sweep_service.normalize_metric_key(payload.template_key, payload.metric_key)

    # SWEEP-WIDE conditions do not vary per trial; instead of writing every trial
    # as "rejected" one by one, the sweep is not created at all (409).
    # Happened live (BUG-12): with quota 0 the sweep was created with 201 +
    # `failed`, and every trial was "rejected" with `quota_exceeded`.
    from app.services import quotas

    not_trainable = NON_TRAINING_TEMPLATES.get(payload.template_key)
    if not_trainable:
        raise ValidationError(not_trainable, code="template_not_trainable")
    await quotas.assert_within(session, payload.project_id)
    if (
        get_template(payload.template_key).requires_tokenization_preview
        and not payload.tokenization_preview_fingerprint
    ):
        raise PreconditionError(
            "For this template the sweep cannot start until the tokenization preview is approved.",
            code="tokenization_preview_required",
        )
    disk = await disk_status(session)
    if disk.over_threshold:
        raise ResourceExhaustedError(
            (
                f"Disk usage is {disk.used_percent:.1f}% against a threshold of "
                f"{disk.threshold_percent}%. The sweep was not queued."
            ),
            code="disk_threshold_exceeded",
            detail={"disk": disk.to_dict()},
        )

    sweep = HyperparameterSweep(
        project_id=payload.project_id,
        name=payload.name,
        template_key=payload.template_key,
        dataset_version_id=payload.dataset_version_id,
        base_model_id=payload.base_model_id,
        strategy=payload.strategy,
        seed=payload.seed,
        search_space_json=dict(payload.search_space),
        base_config_json=dict(payload.base_config),
        metric_key=metric_key,
        requested_trials=len(combinations),
        created_by_id=user_id,
    )
    session.add(sweep)
    await session.flush()

    jobs: list[Any] = []
    rejected: list[dict[str, Any]] = []
    for index, overrides in enumerate(combinations, start=1):
        config = {**payload.base_config, **overrides}
        create = JobCreate(
            project_id=payload.project_id,
            name=f"{payload.name} #{index}",
            template_key=payload.template_key,
            config=config,
            dataset_version_id=payload.dataset_version_id,
            base_model_id=payload.base_model_id,
            fine_tuned_model_name=payload.fine_tuned_model_name or payload.name,
            tags=["sweep"],
            priority=payload.priority,
            tokenization_preview_fingerprint=payload.tokenization_preview_fingerprint,
        )
        try:
            # Each trial is set up in its own SAVEPOINT: the half-done writes of a
            # rejected trial (e.g. the model record) do not pollute the session.
            async with session.begin_nested():
                job = await create_job(session, create, user_id=user_id)
        except (ValidationError, ConflictError, PreconditionError) as error:
            # Trial-SPECIFIC rejection (combination exceeding VRAM, invalid value,
            # early stopping condition...). Previously `PreconditionError`
            # (preflight rejection) was not caught here: a single combination
            # exceeding VRAM failed the WHOLE sweep with 409, and valid trials did
            # not run either (BUG-19).
            detail = dict(getattr(error, "detail", None) or {})
            rejected.append(
                {
                    "overrides": overrides,
                    "code": getattr(error, "code", None),
                    "reason": str(error),
                    "issues": list(detail.pop("issues", None) or []),
                    # Numbers in the code's text (e.g. the template name) are
                    # built in the UI with translation.
                    "detail": {
                        key: value
                        for key, value in detail.items()
                        if isinstance(value, str | int | float)
                    },
                }
            )
            continue
        job.sweep_id = sweep.id
        jobs.append(job)

    if not jobs:
        # If no trial can be queued, the sweep is NOT CREATED: returning 201 +
        # `failed` made the user think "the sweep started" and left a record that
        # would never finish. The rejection reason of each trial is in the response.
        raise PreconditionError(
            "None of the sweep's trials could be queued; the sweep was not created.",
            code="sweep_no_viable_trials",
            detail={
                "rejected": rejected,
                "requested": len(combinations),
                # The COMMON reason that failed all trials (e.g. no dataset selected):
                # it belongs to the sweep itself, not to a trial, and is said once.
                "issues": _common_issues(
                    [
                        entry["issues"]
                        or [
                            {
                                "code": entry["code"],
                                "severity": "error",
                                "message": entry["reason"],
                                "detail": entry.get("detail") or {},
                            }
                        ]
                        for entry in rejected
                    ]
                ),
            },
        )

    sweep.queued_trials = len(jobs)
    sweep.rejected_json = rejected
    await session.flush()
    return sweep, jobs


async def delete_sweep(session: AsyncSession, sweep: Any) -> dict[str, int]:
    """Deletes the sweep; data of trials that RAN is not lost.

    - A sweep with pending or running trials is not deleted: stop it first.
      Otherwise the queued job would run as a trial without an owner.
    - Trials that never ran (cancelled while queued, failed at preflight) are
      only list clutter; they are deleted with the sweep.
    - Trials that ran have checkpoints, metrics, model versions and
      evaluations. They are not deleted: they are detached from the sweep and
      stay on the Trainings page as ordinary trainings; they are managed from
      there (checkpoint deletion, retention policy).
    - The model record opened for the sweep that has no versions is deleted
      too; a model that existed BEFORE the sweep (if the same name was reused)
      is kept.
    """
    from app.models.model import ModelVersion
    from app.models.sweep import HyperparameterSweep

    jobs = (
        (await session.execute(select(TrainingJob).where(TrainingJob.sweep_id == sweep.id)))
        .scalars()
        .all()
    )
    active = [job for job in jobs if not job_state.is_terminal(job.status)]
    if active:
        raise ConflictError(
            "The sweep has pending or running trials; stop the sweep first.",
            code="sweep_active",
            detail={"active": len(active)},
        )
    job_ids = [job.id for job in jobs]
    ran = set(
        (
            await session.execute(select(TrainingRun.job_id).where(TrainingRun.job_id.in_(job_ids)))
        ).scalars()
    )
    never_ran = [job_id for job_id in job_ids if job_id not in ran]
    model_ids = {job.fine_tuned_model_id for job in jobs if job.fine_tuned_model_id}

    # Bulk delete: events and resource allocations go with the cascade in the database.
    if never_ran:
        await session.execute(delete(TrainingJob).where(TrainingJob.id.in_(never_ran)))
    if ran:
        for job in jobs:
            if job.id in ran:
                job.sweep_id = None
    await session.flush()

    removed_models = 0
    for model_id in model_ids:
        model = (
            await session.execute(select(FineTunedModel).where(FineTunedModel.id == model_id))
        ).scalar_one_or_none()
        if model is None or model.created_at < sweep.created_at:
            continue
        in_use = (
            await session.execute(
                select(ModelVersion.id).where(ModelVersion.fine_tuned_model_id == model_id).limit(1)
            )
        ).first() or (
            await session.execute(
                select(TrainingJob.id).where(TrainingJob.fine_tuned_model_id == model_id).limit(1)
            )
        ).first()
        if in_use is None:
            await session.execute(delete(FineTunedModel).where(FineTunedModel.id == model_id))
            removed_models += 1

    await session.execute(delete(HyperparameterSweep).where(HyperparameterSweep.id == sweep.id))
    await session.flush()
    return {
        "deleted_trials": len(never_ran),
        "kept_trials": len(ran),
        "deleted_models": removed_models,
    }


def time_limit_issue(duration: dict[str, Any]) -> PreflightIssue | None:
    """Warning if the measured duration estimate exceeds the job duration limit.

    Live (2026-10-21): a ~34-hour training was queued with a 24-hour limit and
    preflight said nothing. Without a measurement (first time for this model
    on this hardware) no number is made up; the watcher during the run warns
    in the first minutes (`runner._watch_deadline`).
    """
    if not duration.get("measured"):
        return None
    estimate = int(duration.get("seconds_p50") or 0)
    hours = settings.training_job_timeout_hours
    limit = hours * 3600
    if estimate <= limit:
        return None
    resumes_needed = math.ceil(estimate / limit) - 1
    auto = settings.training_auto_resume_max
    variant = "auto" if resumes_needed <= auto else ("auto_short" if auto else "manual")
    head = f"The estimated duration (~{estimate // 3600} h) exceeds the job time limit ({hours} h)."
    tail = {
        "auto": (
            f" Training stops at the limit and resumes from its last checkpoint on its own "
            f"({resumes_needed} times)."
        ),
        "auto_short": (
            f" It needs {resumes_needed} resumes but the automatic resume limit is {auto}: "
            "resume the rest by hand or lower max_steps."
        ),
        "manual": (
            " Automatic resume is off: training stops at the limit and you need to "
            "resume it by hand."
        ),
    }[variant]
    return PreflightIssue(
        code="duration_exceeds_time_limit",
        severity="warning",
        message=head + tail,
        field="max_steps",
        detail={
            "estimate_seconds": estimate,
            "limit_seconds": limit,
            "resumes_needed": resumes_needed,
            "auto_resume_max": auto,
            "variant": variant,
        },
    )


# Suffix(es) added to the resume job's name: only the last one stays in the chain.
# `devam` is the Turkish suffix of job names created before the English one.
_RESUME_SUFFIX = re.compile(r"(?: \((?:resume|devam) @\d+\))+$")


async def create_resume_job(
    session: AsyncSession,
    job: TrainingJob,
    *,
    checkpoint_id: uuid.UUID | None,
    user_id: uuid.UUID | None,
    name_suffix: str | None = None,
    auto: bool = False,
) -> TrainingJob:
    """Creates a new job to resume from a checkpoint (Section 15.1).

    `user_id` None: a resume opened by the system (automatic resume after the
    duration limit, services/auto_resume.py); `auto` is marked in the event
    and the chain is counted.
    """
    spec = get_template(job.template_key)
    if not spec.supports_resume:
        raise ConflictError(
            f"The '{spec.key}' template does not support resuming from a checkpoint.",
            code="resume_unsupported",
        )
    # If the source job is still queued/running, resuming creates a SECOND copy:
    # when the source finishes, two jobs train from the same checkpoint (BUG-7).
    # We first wait for the source to finish (or be cancelled).
    if job_state.is_active(job.status):
        raise ConflictError(
            f"The job is still '{job.status}'; wait for it to finish or cancel it before resuming.",
            code="job_still_active",
            detail={"status": job.status},
        )

    checkpoint = await _resolve_resume_checkpoint(session, job, checkpoint_id)
    # If a resume job from the same checkpoint is already pending/running, a second
    # one is not opened: a double click or two tabs must not run the same training twice.
    duplicate = (
        await session.execute(
            select(TrainingJob.id).where(
                TrainingJob.resume_from_checkpoint_id == checkpoint.id,
                TrainingJob.status.in_([str(s) for s in job_state.ACTIVE]),
            )
        )
    ).first()
    if duplicate is not None:
        raise ConflictError(
            "A job resuming from this checkpoint is already queued or running.",
            code="resume_already_active",
            detail={"job_id": str(duplicate[0])},
        )
    suffix = name_suffix or f"resume @{checkpoint.step}"
    # The name does not grow in the chain: "x (resume @4000)" instead of
    # "x (resume @2000) (resume @4000)". The name field is 200 characters; if a long
    # name + suffix does not fit, the name is trimmed and the suffix stays.
    base = _RESUME_SUFFIX.sub("", job.name)
    tail = f" ({suffix})"
    resumed = TrainingJob(
        project_id=job.project_id,
        name=f"{base[: 200 - len(tail)]}{tail}",
        template_key=job.template_key,
        template_version=job.template_version,
        config_json=dict(job.config_json or {}),
        dataset_version_id=job.dataset_version_id,
        base_model_id=job.base_model_id,
        fine_tuned_model_id=job.fine_tuned_model_id,
        status=str(JobStatus.QUEUED),
        stage=str(TrainingStage.QUEUED),
        priority=job.priority,
        queued_at=utcnow(),
        estimated_vram_mb=job.estimated_vram_mb,
        vram_estimate_json=dict(job.vram_estimate_json or {}),
        provider_kind=job.provider_kind,
        is_mock=job.is_mock,
        tags=[*(job.tags or []), *(["resumed"] if "resumed" not in (job.tags or []) else [])],
        resume_from_checkpoint_id=checkpoint.id,
        # The resume continues with the backend that wrote the checkpoint: the
        # optimizer state and LoRA layers are restored with the same setup.
        training_backend=job.training_backend,
        # The resume uses the same card request (Automatic or the selected card).
        requested_device_index=job.requested_device_index,
        # `retry_of_job_id` is left empty ON PURPOSE: that field means "automatic
        # shrunk retry after OOM". When it was set on a resume job, the list showed
        # the "auto-shrunk" badge, and if the resume job hit OOM no automatic
        # shrinking was done at all (BUG-8). The source job can be traced through
        # the checkpoint (and the event below).
        created_by_id=user_id,
    )
    session.add(resumed)
    await session.flush()
    session.add(
        JobEvent(
            job_id=resumed.id,
            ts=utcnow(),
            type="status",
            payload_json={
                "status": str(JobStatus.QUEUED),
                "resumed_from_job_id": str(job.id),
                "resume_checkpoint_id": str(checkpoint.id),
                "resume_step": checkpoint.step,
                "auto": auto,
            },
        )
    )
    await session.flush()
    return resumed


# The previous version's adapter is loaded with ITS OWN settings
# (training/common/peft_init.py: `PeftModel.from_pretrained`): rank, alpha,
# dropout and target layers come from the source. Form values cannot be applied.
ADAPTER_FIELDS: Final[tuple[str, ...]] = (
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "target_modules_preset",
    "target_modules",
    "modules_to_save",
)


async def source_adapter_config(
    session: AsyncSession, version_id: uuid.UUID
) -> dict[str, Any] | None:
    """Config of the job that produced the model version (for adapter settings); else None."""
    from app.models.model import ModelVersion

    version = await session.get(ModelVersion, version_id)
    if version is None or version.source_run_id is None:
        return None
    config: dict[str, Any] | None = (
        await session.execute(
            select(TrainingJob.config_json)
            .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
            .where(TrainingRun.id == version.source_run_id)
        )
    ).scalar_one_or_none()
    return dict(config) if config else None


def adopt_source_adapter(
    resolved: dict[str, Any],
    source: dict[str, Any],
    *,
    config_fields: set[str],
    requested: set[str],
) -> dict[str, dict[str, Any]]:
    """Writes the source's adapter settings into `resolved`; returns requested ones that changed.

    The LoRA fields in the form used to be written to the job record but were
    never applied in the container: the record and the VRAM estimate differed
    from what really ran.
    """
    changes: dict[str, dict[str, Any]] = {}
    for field in ADAPTER_FIELDS:
        if field not in config_fields or field not in source:
            continue
        used = source[field]
        if field in requested and resolved.get(field) != used:
            changes[field] = {"requested": resolved.get(field), "used": used}
        resolved[field] = used
    return changes


async def resolve_init_from_version(
    session: AsyncSession,
    version_id: uuid.UUID,
    *,
    project_id: uuid.UUID,
    template_key: str,
    base_model_id: uuid.UUID | None,
) -> tuple[Any, str]:
    """Validates a request to START from a previous model version.

    Returns: (checkpoint, s3_prefix).

    SFT -> DPO is a standard step of the LLM pipeline; the platform had both
    templates but they could not be chained. This path enables it.

    The difference from resuming is deliberate and must be kept: here only
    the WEIGHTS are taken. The optimizer is built from scratch, the step
    counter starts from 0, and the template may differ. Making the user say
    "I am resuming" while running training from scratch would be wrong.

    Today only causal LM templates that produce an adapter can be chained:
    a LoRA adapter sits on top of a specific architecture. Others are not
    skipped SILENTLY; they are rejected WITH THE REASON.
    """
    from app.models.model import ModelVersion
    from app.services.evaluation import assert_weights_present
    from app.templates import get_template

    target = get_template(template_key)
    if not target.supports_init_from:
        raise ValidationError(
            f"The '{template_key}' template cannot start from another model's "
            "weights. Currently only text-generation templates that produce "
            "an adapter can be chained (SFT, preference optimization, continued "
            "pre-training).",
            code="init_from_unsupported_template",
            detail={"template_key": template_key},
        )

    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Model version not found.", code="model_version_not_found")
    if version.is_mock:
        raise ValidationError(
            "Training cannot start from a mock (DEMO) version: those weights "
            "do not come from real training.",
            code="init_from_mock_version",
        )

    # Verifies the weights REALLY exist: starting from a version whose checkpoint
    # was deleted would silently mean starting from the base model.
    await assert_weights_present(session, version)

    source_job = (
        await session.execute(
            select(TrainingJob)
            .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
            .where(TrainingRun.id == version.source_run_id)
        )
    ).scalar_one_or_none()
    if source_job is None:
        raise ConflictError(
            "The run that produced the version was not found.", code="init_from_run_missing"
        )
    if source_job.project_id != project_id:
        raise ForbiddenError(
            "The model version belongs to another project.", code="init_from_other_project"
        )

    source = get_template(source_job.template_key)
    if not source.supports_init_from:
        raise ValidationError(
            f"The source version was produced with the '{source_job.template_key}' "
            "template and carries no adapter that can be chained.",
            code="init_from_incompatible_source",
            detail={"source_template": source_job.template_key},
        )
    if base_model_id is not None and source_job.base_model_id != base_model_id:
        raise ValidationError(
            "Chaining works on the same base model: an adapter cannot be loaded on "
            "top of another architecture. Choose the same base model for the new "
            "job as the source version's.",
            code="init_from_base_model_mismatch",
        )

    checkpoint = (
        await session.execute(
            select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
        )
    ).scalar_one()
    return checkpoint, checkpoint.s3_prefix


async def assert_resume_checkpoint_usable(
    session: AsyncSession,
    checkpoint_id: uuid.UUID,
    *,
    project_id: uuid.UUID,
    template_key: str,
    base_model_id: uuid.UUID | None,
) -> Checkpoint:
    """Is the checkpoint to resume from really VALID for this job?

    This check existed on the "Devam ettir" (resume) path
    (`create_resume_job`) but NOT on its sibling, the direct job creation
    path: `resume_from_checkpoint_id` in the `POST /training/jobs` body was
    saved without any validation.

    Verified live: a `text-classification` checkpoint was given as the
    starting point of an `audio-classification` job and the API returned
    **201**. The container would either crash or - worse - silently train
    from a wrong starting point.

    Checked: does the checkpoint exist, is it deleted, is it in the same
    project, was it produced from the same template, with the same base
    model. Without the last one, a LoRA adapter would be loaded on top of
    another architecture.
    """
    checkpoint = (
        await session.execute(select(Checkpoint).where(Checkpoint.id == checkpoint_id))
    ).scalar_one_or_none()
    if checkpoint is None:
        raise NotFoundError("Checkpoint not found.", code="checkpoint_not_found")
    if checkpoint.deleted_at is not None:
        raise ConflictError(
            "This checkpoint was deleted; training cannot resume from it.",
            code="checkpoint_deleted",
        )

    source = (
        await session.execute(
            select(TrainingJob)
            .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
            .where(TrainingRun.id == checkpoint.run_id)
        )
    ).scalar_one_or_none()
    if source is None:
        raise ConflictError(
            "The run that produced the checkpoint was not found.", code="checkpoint_orphaned"
        )

    if source.project_id != project_id:
        raise ForbiddenError(
            "The checkpoint belongs to another project.", code="checkpoint_other_project"
        )
    if source.template_key != template_key:
        raise ValidationError(
            f"The checkpoint was produced with the '{source.template_key}' template; "
            f"this job uses '{template_key}'. Resuming works within the same template. "
            "To START from another model's weights, use "
            "`init_from_model_version_id`.",
            code="checkpoint_template_mismatch",
            detail={"checkpoint_template": source.template_key, "job_template": template_key},
        )
    if base_model_id is not None and source.base_model_id != base_model_id:
        raise ValidationError(
            "The checkpoint was produced from another base model; its adapter cannot "
            "be loaded on top of this architecture.",
            code="checkpoint_base_model_mismatch",
        )
    return checkpoint


async def _resolve_resume_checkpoint(
    session: AsyncSession, job: TrainingJob, checkpoint_id: uuid.UUID | None
) -> Checkpoint:
    run = await latest_run(session, job.id)
    if run is None:
        raise ConflictError("This job has no run to resume.", code="no_run")

    if checkpoint_id is not None:
        checkpoint = (
            await session.execute(
                select(Checkpoint).where(
                    Checkpoint.id == checkpoint_id, Checkpoint.run_id == run.id
                )
            )
        ).scalar_one_or_none()
    else:
        checkpoint = (
            await session.execute(
                select(Checkpoint)
                .where(Checkpoint.run_id == run.id, Checkpoint.deleted_at.is_(None))
                .order_by(Checkpoint.step.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

    if checkpoint is None or checkpoint.deleted_at is not None:
        raise ConflictError("No checkpoint to resume from was found.", code="no_checkpoint")
    return checkpoint


async def create_downscaled_retry(
    session: AsyncSession, job: TrainingJob, *, during_load: bool = False
) -> TrainingJob | None:
    """Requeues once with automatic downgrade after OOM (Section 8.3).

    `during_load`: memory ran out while loading the model (before the first
    step); a retry only makes sense with 4-bit loading (see `downscale_config`).
    """
    if job.retry_of_job_id is not None:
        log.info("training_job.retry_limit_reached", job_id=str(job.id))
        return None
    # A job whose cancellation was requested is not requeued even if it ends with
    # OOM (e.g. while writing the cancel checkpoint): the user wanted to stop it.
    if job.cancel_requested_at is not None:
        log.info("training_job.retry_skipped_cancelled", job_id=str(job.id))
        return None

    kbit_supported = True
    if during_load:
        from app.services import nodes

        kbit_supported = nodes.supports_bitsandbytes(await nodes.current_node(session))
    downscaled = downscale_config(
        dict(job.config_json or {}), during_load=during_load, kbit_supported=kbit_supported
    )
    if downscaled is None:
        return None
    new_config, note = downscaled

    retry = TrainingJob(
        project_id=job.project_id,
        name=f"{job.name} (auto-downscaled)",
        template_key=job.template_key,
        template_version=job.template_version,
        config_json=new_config,
        dataset_version_id=job.dataset_version_id,
        base_model_id=job.base_model_id,
        fine_tuned_model_id=job.fine_tuned_model_id,
        status=str(JobStatus.QUEUED),
        stage=str(TrainingStage.QUEUED),
        priority=max(1, job.priority - 1),
        queued_at=utcnow(),
        provider_kind=job.provider_kind,
        is_mock=job.is_mock,
        # The shrunk setting needs less memory than the source; the source's
        # estimate is an upper bound. If left empty, the memory ledger could not
        # know how much the job asks for.
        estimated_vram_mb=job.estimated_vram_mb,
        tags=[*(job.tags or []), "auto-downscaled"],
        retry_of_job_id=job.id,
        # If it is a sweep trial, the retry is in the same sweep: its result enters
        # the ranking and the sweep is not counted "done" before it finishes.
        sweep_id=job.sweep_id,
        training_backend=job.training_backend,
        requested_device_index=job.requested_device_index,
        # The retry keeps the source job's STARTING point: from the same
        # checkpoint if it is a resume job, from the same version's weights if it
        # is a chained job. Otherwise the post-OOM retry would silently train from
        # scratch (from the base model).
        resume_from_checkpoint_id=job.resume_from_checkpoint_id,
        init_from_model_version_id=job.init_from_model_version_id,
        created_by_id=job.created_by_id,
    )
    session.add(retry)
    await session.flush()
    session.add(
        JobEvent(
            job_id=retry.id,
            ts=utcnow(),
            type="status",
            payload_json={
                "status": str(JobStatus.QUEUED),
                "auto_downscaled": True,
                "change": note,
                "retry_of_job_id": str(job.id),
            },
        )
    )
    log.warning("training_job.auto_downscaled", job_id=str(job.id), change=note)
    return retry


async def list_jobs(
    session: AsyncSession,
    *,
    project_id: uuid.UUID | None,
    status: list[str] | None,
    template_key: str | None,
    limit: int,
    offset: int,
    search: str | None = None,
    project_ids: list[uuid.UUID] | None = None,
) -> tuple[list[TrainingJob], int]:
    """`project_ids`: access scope (None = no narrowing, admin only)."""
    stmt = select(TrainingJob)
    count_stmt = select(func.count(TrainingJob.id))
    if project_id is not None:
        stmt = stmt.where(TrainingJob.project_id == project_id)
        count_stmt = count_stmt.where(TrainingJob.project_id == project_id)
    if project_ids is not None:
        stmt = stmt.where(TrainingJob.project_id.in_(project_ids))
        count_stmt = count_stmt.where(TrainingJob.project_id.in_(project_ids))
    if status:
        stmt = stmt.where(TrainingJob.status.in_(status))
        count_stmt = count_stmt.where(TrainingJob.status.in_(status))
    if template_key:
        stmt = stmt.where(TrainingJob.template_key == template_key)
        count_stmt = count_stmt.where(TrainingJob.template_key == template_key)
    if search:
        pattern = f"%{search.strip().lower()}%"
        condition = func.lower(TrainingJob.name).like(pattern)
        stmt = stmt.where(condition)
        count_stmt = count_stmt.where(condition)

    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (
        await session.execute(
            stmt.order_by(TrainingJob.created_at.desc()).limit(limit).offset(offset)
        )
    ).scalars()
    return list(rows), total


async def delete_job(session: AsyncSession, job: TrainingJob) -> dict[str, int]:
    """Deletes a finished training with its runs, metrics, logs and files.

    Training used to be undeletable; a broken or cancelled training also left
    the dataset it used undeletable (lineage protection). Not deleted:

    - a pending or running job (`job_active`): cancel it first;
    - a sweep trial (`job_in_sweep`): it is managed together with the sweep;
    - a job that produced model versions (`job_has_model_versions`): which
      training the version came from would be lost;
    - a job whose checkpoint was evaluated (`job_has_evaluations`): the
      evaluation results would go with the cascade.

    The model record opened by this job that has no other use (no versions and
    no other jobs) is deleted too.
    """
    from app.models.evaluation import EvaluationRun
    from app.models.model import ModelVersion
    from app.services import storage

    if not job_state.is_terminal(job.status):
        raise ConflictError(
            "A pending or running training cannot be deleted; cancel it first.",
            code="job_active",
            detail={"status": job.status},
        )
    if job.sweep_id is not None:
        raise ConflictError(
            "This training is a trial of a sweep; it is managed together with the sweep.",
            code="job_in_sweep",
            detail={"sweep_id": str(job.sweep_id)},
        )
    run_ids = list(
        (await session.execute(select(TrainingRun.id).where(TrainingRun.job_id == job.id)))
        .scalars()
        .all()
    )
    versions = (
        (
            await session.execute(
                select(func.count())
                .select_from(ModelVersion)
                .where(ModelVersion.source_run_id.in_(run_ids))
            )
        ).scalar_one()
        if run_ids
        else 0
    )
    if versions:
        raise ConflictError(
            "Model versions were produced from this training; delete the versions "
            "first or keep the training.",
            code="job_has_model_versions",
            detail={"versions": int(versions)},
        )
    evaluations = (
        (
            await session.execute(
                select(func.count())
                .select_from(EvaluationRun)
                .join(Checkpoint, Checkpoint.id == EvaluationRun.checkpoint_id)
                .where(Checkpoint.run_id.in_(run_ids))
            )
        ).scalar_one()
        if run_ids
        else 0
    )
    if evaluations:
        raise ConflictError(
            "Checkpoints of this training were evaluated; delete the evaluations first.",
            code="job_has_evaluations",
            detail={"evaluations": int(evaluations)},
        )

    objects = 0
    for run_id in run_ids:
        objects += await storage.delete_prefix(settings.s3_bucket_artifacts, f"runs/{run_id}/")

    model_id = job.fine_tuned_model_id
    await session.delete(job)
    await session.flush()

    model_deleted = 0
    if model_id is not None:
        still_used = (
            await session.execute(
                select(ModelVersion.id).where(ModelVersion.fine_tuned_model_id == model_id).limit(1)
            )
        ).first() or (
            await session.execute(
                select(TrainingJob.id).where(TrainingJob.fine_tuned_model_id == model_id).limit(1)
            )
        ).first()
        model = await session.get(FineTunedModel, model_id)
        if model is not None and not still_used:
            await session.delete(model)
            model_deleted = 1
    await session.flush()
    log.info("training.job_deleted", job_id=str(job.id), runs=len(run_ids), objects=objects)
    return {
        "runs_deleted": len(run_ids),
        "objects_deleted": objects,
        "model_deleted": model_deleted,
    }
