"""PREVIEW of the `config.json` handed to the training container.

Why a separate module: the user fills in a form in the UI, but what runs
behind it is a JSON file and a `docker run` call. Without seeing that gap it
is hard to say "I know what I am running".

The only value of the preview is being CORRECT. That is why the
`build_container_payload` function below is called both by the preview and
by the REAL run (see `app/workers/runner.py::_prepare_workspace`). A
separate "sample" payload would drift from reality over time and give the
user wrong information.

The no-secrets rule applies here too (Section 0.2): in the environment
variable list, tokens and passwords show only their name and where they
come from, not their VALUE.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.dataset import Dataset, DatasetFile, DatasetVersion
from app.models.enums import DatasetFileRole
from app.models.model import BaseModelCatalog
from app.models.outputs import Checkpoint
from app.services import hf_access
from app.templates import get_template

# The VALUE of these variables is never shown.
SECRET_ENV_NAMES = {
    "HF_TOKEN",
    "PLATFORM_JOB_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SESSION_TOKEN",
    "MINIO_ROOT_PASSWORD",
}

PLACEHOLDER_RUN_ID = "00000000-0000-0000-0000-000000000000"


def build_container_payload(
    *,
    run_id: str,
    mlflow_run_id: str | None,
    template_key: str,
    config: dict[str, Any],
    dataset_meta: dict[str, Any],
    base_model_meta: dict[str, Any],
    total_steps: int | None,
    resume_prefix: str | None,
    init_from_prefix: str | None = None,
    training_backend: str | None = None,
    instruction_mix: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Contents of `/workspace/config.json`.

    The SINGLE source of truth: both the real run and the preview call this.
    """
    return {
        "run_id": run_id,
        "mlflow_run_id": mlflow_run_id,
        "template": template_key,
        "config": config,
        "dataset": dataset_meta,
        "base_model": base_model_meta,
        "total_steps": total_steps,
        "resume_from_checkpoint": resume_prefix,
        # STARTING point of the weights. Not the same as
        # `resume_from_checkpoint`: there the training state is restored, here
        # only the weights are taken and the optimizer is built from scratch.
        "init_from_weights": init_from_prefix,
        # Instruction-preservation mix (SFT): its files are under `data/mix/`
        # (services/instruction_mix.py). None if not selected.
        "instruction_mix": instruction_mix,
        # Training backend resolved when the job was created (hf | unsloth). The
        # script reads it at process start so it can load Unsloth BEFORE
        # transformers (training/common/backend_bootstrap.py).
        "training_backend": training_backend or "hf",
        "output_dir": "/workspace/output",
        "data_dir": "/workspace/data",
        "artifact_bucket": settings.s3_bucket_artifacts,
        "artifact_prefix": f"runs/{run_id}",
    }


def _container_hf_home() -> str:
    """The HF_HOME the training container will ACTUALLY see.

    `local-docker` passes not the API's own HF_HOME (/cache/hf) but the path
    chosen for the mounted cache; the preview must show the same value.
    """
    if settings.compute_provider == "local-docker":
        from app.compute.local_docker import container_hf_home

        return container_hf_home()
    return settings.hf_home


def _noted(code: str, message: str) -> dict[str, str]:
    """Environment variable note: UI text comes from `note_code`, `note` is the fallback."""
    return {"note": message, "note_code": code}


def container_environment(
    *, hf_token_configured: bool, hf_access: str = "download"
) -> list[dict[str, Any]]:
    """Environment variables passed to the container (values masked)."""
    from app.compute import egress

    scoped = settings.s3_credential_mode == "scoped"
    entries: list[dict[str, Any]] = [
        {"name": "RUN_ID", "value": "<run id>", "secret": False},
        {"name": "JOB_ID", "value": "<job id>", "secret": False},
        {"name": "WORKSPACE", "value": "/workspace", "secret": False},
        {"name": "PLATFORM_API_URL", "value": settings.platform_api_url, "secret": False},
        {
            "name": "PLATFORM_JOB_TOKEN",
            "value": None,
            "secret": True,
            **_noted("job_token", "Short-lived token issued only for this run."),
        },
        {"name": "MLFLOW_TRACKING_URI", "value": settings.mlflow_tracking_uri, "secret": False},
        {"name": "MLFLOW_RUN_ID", "value": "<mlflow run id>", "secret": False},
        {"name": "S3_ENDPOINT", "value": settings.s3_endpoint, "secret": False},
        {"name": "S3_BUCKET", "value": settings.s3_bucket_artifacts, "secret": False},
        {
            "name": "AWS_ACCESS_KEY_ID",
            "value": None,
            "secret": True,
            **(
                _noted(
                    "s3_scoped",
                    "Temporary credential per job, authorized only for this job's prefix "
                    "(MinIO STS).",
                )
                if scoped
                else _noted("s3_root", "MinIO root credential (S3_CREDENTIAL_MODE=root).")
            ),
        },
        {"name": "AWS_SECRET_ACCESS_KEY", "value": None, "secret": True},
        *([{"name": "AWS_SESSION_TOKEN", "value": None, "secret": True}] if scoped else []),
        {"name": "HF_HOME", "value": _container_hf_home(), "secret": False},
        {"name": "TOKENIZERS_PARALLELISM", "value": "false", "secret": False},
        {"name": "USE_HUB_KERNELS", "value": "NO", "secret": False},
    ]
    # With network egress closed the providers really pass these
    # (egress.offline_environment); the preview shows the same list.
    for name, value in egress.offline_environment(settings.allow_training_egress).items():
        entries.append(
            {
                "name": name,
                "value": value,
                "secret": False,
                **_noted(
                    "hf_offline", "Network egress is off; the model is read only from the cache."
                ),
            }
        )
    # P8: the token is given only if the job downloads a gated/private model.
    if hf_access == "none":
        entries.append(
            {
                "name": "HF_TOKEN",
                "value": None,
                "secret": True,
                **_noted(
                    "hf_token_not_needed",
                    "NOT GIVEN: the model is public; the job downloads without a token.",
                ),
                "configured": hf_token_configured,
            }
        )
        return entries
    entries.append(
        {
            "name": "HF_TOKEN",
            "value": None,
            "secret": True,
            **(
                _noted(
                    "hf_token_configured",
                    "Gated/private model: the download token (Settings > Credentials) is given.",
                )
                if hf_token_configured
                else _noted(
                    "hf_token_missing", "NOT CONFIGURED — gated models cannot be downloaded."
                )
            ),
            "configured": hf_token_configured,
        }
    )
    return entries


def network_summary() -> dict[str, Any]:
    """The job's network access: the same rule the real provider applies.

    It used to say a fixed "network access open; closed mode not enforced";
    ALLOW_TRAINING_EGRESS=false is now enforced at the network level (compute/egress).
    """
    if settings.allow_training_egress:
        return {
            "code": "egress_open",
            "message": (
                "Network access is open (ALLOW_TRAINING_EGRESS=true): the model can be "
                "downloaded from Hugging Face."
            ),
            "detail": {},
        }
    if settings.compute_provider == "local-process":
        from app.compute import egress

        return {
            "code": "egress_not_enforced",
            "message": egress.PROCESS_NOT_ENFORCED_MESSAGE,
            "detail": {"provider": settings.compute_provider},
        }
    network = settings.training_isolated_network
    return {
        "code": "egress_isolated",
        "message": (
            f"Network egress is off: the job runs on the `{network}` network, which has no "
            "internet access and reaches only MinIO, MLflow and the API. The model is read "
            "from the shared HF cache."
        ),
        "detail": {"network": network},
    }


# Container exit codes (training/common/reporter.py EXIT_*).
EXIT_CODES: dict[str, str] = {
    "0": "success",
    "1": "general error",
    "2": "OOM",
    "3": "cancelled (clean exit after SIGTERM)",
}

# (code, fallback text): the UI builds it from `runPreviewText.<code>`.
PREVIEW_NOTES: tuple[tuple[str, str], ...] = (
    (
        "config_json_path",
        "This JSON is available inside the container as `/workspace/config.json`.",
    ),
    (
        "placeholder_ids",
        "`run_id` and `mlflow_run_id` are generated when the run is queued; placeholders here.",
    ),
    (
        "dataset_copy",
        "Dataset files are copied under `/workspace/data`; the split manifest is "
        "computed ONCE on the platform and the container only applies it.",
    ),
    (
        "secrets_hidden",
        "Secret values are not shown; only which variable is passed is listed.",
    ),
)


async def build_preview(
    session: AsyncSession,
    *,
    template_key: str,
    config: dict[str, Any],
    dataset_version_id: uuid.UUID | None,
    base_model_id: uuid.UUID | None,
    resume_from_checkpoint_id: uuid.UUID | None,
    hf_token_configured: bool,
    init_from_model_version_id: uuid.UUID | None = None,
    raw_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full preview for the UI form, produced before queueing.

    `raw_config`: the fields the client SENT. If given, a `dataset_format`
    that was not sent is filled from the dataset's stored format - as in the
    real run (`create_job`).
    """
    spec = get_template(template_key)
    config = dict(config)

    dataset_meta: dict[str, Any] = {}
    total_steps: int | None = None
    from app.services import instruction_mix

    mix = await instruction_mix.mix_meta(session, config)
    if dataset_version_id is not None:
        version = (
            await session.execute(
                select(DatasetVersion).where(DatasetVersion.id == dataset_version_id)
            )
        ).scalar_one_or_none()
        if version is not None:
            dataset = (
                await session.execute(select(Dataset).where(Dataset.id == version.dataset_id))
            ).scalar_one()
            all_files = list(
                (
                    await session.execute(
                        select(DatasetFile)
                        .where(DatasetFile.dataset_version_id == version.id)
                        .order_by(DatasetFile.created_at, DatasetFile.id)
                    )
                ).scalars()
            )
            # Same distinction as the runner: media assets are copied but not
            # listed one by one in the file list.
            files = [f for f in all_files if f.role != str(DatasetFileRole.ASSET)]
            asset_count = sum(1 for f in all_files if f.role == str(DatasetFileRole.ASSET))
            dataset_meta = {
                "format": dataset.dataset_format,
                "modality": dataset.modality,
                "task_type": dataset.task_type,
                "content_hash": version.content_hash,
                "split_hash": version.split_hash,
                "row_count": version.row_count,
                "files": [
                    {
                        "filename": file_row.filename,
                        "role": file_row.role,
                        "rows": file_row.row_count,
                        "sha256": file_row.sha256,
                    }
                    for file_row in files
                ],
                "asset_count": asset_count,
                "split_manifest": "_splits.jsonl",
            }

            from app.services.training_jobs import (
                estimate_total_steps,
                resolve_dataset_format,
                train_row_count,
            )

            if raw_config is not None:
                resolve_dataset_format(spec, raw_config, config, dataset.dataset_format)
            effective_batch = int(config.get("per_device_batch_size", 1)) * int(
                config.get("gradient_accumulation_steps", 1)
            )
            domain_rows = train_row_count(version)
            total_steps = estimate_total_steps(
                row_count=domain_rows + instruction_mix.mixed_rows(domain_rows, mix),
                num_epochs=float(config.get("num_epochs", 1)),
                effective_batch=effective_batch,
                max_steps=config.get("max_steps"),
            )

    base_model_meta: dict[str, Any] = {}
    if base_model_id is not None:
        base_model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == base_model_id)
            )
        ).scalar_one_or_none()
        if base_model is not None:
            base_model_meta = {
                "key": base_model.key,
                "hf_id": base_model.hf_id,
                "local_path": base_model.local_path,
                "family": base_model.family,
                "license": base_model.license,
                "requires_hf_token": base_model.requires_hf_token,
            }

    resume_prefix: str | None = None
    if resume_from_checkpoint_id is not None:
        checkpoint = (
            await session.execute(
                select(Checkpoint).where(Checkpoint.id == resume_from_checkpoint_id)
            )
        ).scalar_one_or_none()
        if checkpoint is not None:
            resume_prefix = checkpoint.s3_prefix

    init_from_prefix: str | None = None
    if init_from_model_version_id is not None:
        from app.models.model import ModelVersion

        model_version = (
            await session.execute(
                select(ModelVersion).where(ModelVersion.id == init_from_model_version_id)
            )
        ).scalar_one_or_none()
        if model_version is not None and model_version.source_checkpoint_id is not None:
            source = (
                await session.execute(
                    select(Checkpoint).where(Checkpoint.id == model_version.source_checkpoint_id)
                )
            ).scalar_one_or_none()
            if source is not None:
                init_from_prefix = source.s3_prefix
        # The config sent to the container also carries the source's adapter settings
        # (same rule as the real job: training_jobs.adopt_source_adapter).
        from app.services import training_jobs

        source_config = await training_jobs.source_adapter_config(
            session, init_from_model_version_id
        )
        if source_config:
            training_jobs.adopt_source_adapter(
                config,
                source_config,
                config_fields=set(spec.config_model.model_fields),
                requested=set(),
            )

    # Same decision as the real job (preflight and job creation call the same function).
    from app.services import nodes, training_backend

    decision = training_backend.decide(
        template_key=template_key,
        config=config,
        node=await nodes.current_node(session),
        family=base_model_meta.get("family"),
    )
    training_backend.fill_backend_defaults(config, decision.backend)
    payload = build_container_payload(
        # The real id is generated at queueing time; a placeholder in the preview.
        run_id=PLACEHOLDER_RUN_ID,
        mlflow_run_id=None,
        template_key=template_key,
        config=config,
        dataset_meta=dataset_meta,
        base_model_meta=base_model_meta,
        total_steps=total_steps,
        resume_prefix=resume_prefix,
        init_from_prefix=init_from_prefix,
        training_backend=decision.backend,
        instruction_mix=mix,
    )

    workspace = f"{settings.host_workspace_root.rstrip('/')}/<run-id>"
    network = network_summary()
    return {
        "config_json": payload,
        "container": {
            "image": training_backend.image_for(template_key, decision.backend),
            "entrypoint": spec.entrypoint,
            "requires_gpu": spec.requires_gpu,
            # Every training job is queued on the GPU queue (POST /training/jobs ->
            # QUEUE_GPU); a template that needs no GPU also waits there.
            # The preview used to say `cpu` and contradicted the real queue (BUG-4).
            "queue": "gpu",
            "user": "trainer (uid 1000)",
            # The network rule the provider ACTUALLY applies (S14: writing as if
            # there were isolation and writing as if there were none are both wrong).
            # `network` is the old format (text only); `network_item` is coded.
            "network": network["message"],
            "network_item": network,
            "mounts": [
                {"host": f"{workspace}", "container": "/workspace", "mode": "rw"},
            ],
            "workdir": "/workspace",
            "exit_codes": dict(EXIT_CODES),
        },
        "environment": container_environment(
            hf_token_configured=hf_token_configured,
            hf_access=hf_access.for_catalog_meta(base_model_meta),
        ),
        # `notes` is the old format; `note_items` carries the same notes coded, in the same order.
        "notes": [message for _, message in PREVIEW_NOTES],
        "note_items": [{"code": code, "message": message} for code, message in PREVIEW_NOTES],
    }
