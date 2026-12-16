"""Egitim konteynerine verilecek `config.json`'in ONIZLEMESI.

Neden ayri bir modul: kullanici arayuzden form doldurur, ama arkada calisan
sey bir JSON dosyasi ve bir `docker run` cagrisidir. Bu boslugu gormeden
"neyi calistirdigimi biliyorum" demek zordur.

Onizlemenin tek degeri DOGRU olmasidir. Bu yuzden asagidaki
`build_container_payload` fonksiyonu hem onizleme hem de GERCEK calistirma
tarafindan cagirilir (bkz. `app/workers/runner.py::_prepare_workspace`).
Ayri bir "ornek" payload uretilseydi zamanla gercekten sapardi ve
kullaniciya yanlis bilgi verirdi.

Sir gostermeme kurali burada da gecerli (Bolum 0.2): ortam degiskenleri
listesinde token ve parolalarin DEGERI degil, yalnizca adi ve nereden
geldigi gosterilir.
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

# Bu degiskenlerin DEGERI hicbir zaman gosterilmez.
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
    """`/workspace/config.json` icerigi.

    TEK dogruluk kaynagidir: gercek calistirma da onizleme de bunu cagirir.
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
        # Agirliklarin BASLANGIC noktasi. `resume_from_checkpoint` ile
        # ayni sey degildir: orada egitim durumu geri yuklenir, burada
        # yalnizca agirliklar alinir ve optimizer sifirdan kurulur.
        "init_from_weights": init_from_prefix,
        # Talimat koruma karisimi (SFT): dosyalari `data/mix/` altinda
        # (services/instruction_mix.py). Secilmemisse None.
        "instruction_mix": instruction_mix,
        # Is olusturulurken cozulen egitim arka ucu (hf | unsloth). Betik
        # Unsloth'u transformers'tan ONCE yukleyebilmek icin bunu surec
        # basinda okur (training/common/backend_bootstrap.py).
        "training_backend": training_backend or "hf",
        "output_dir": "/workspace/output",
        "data_dir": "/workspace/data",
        "artifact_bucket": settings.s3_bucket_artifacts,
        "artifact_prefix": f"runs/{run_id}",
    }


def _container_hf_home() -> str:
    """Egitim konteynerinin GERCEKTEN gorecegi HF_HOME.

    `local-docker` API'nin kendi HF_HOME'unu (/cache/hf) degil, baglanan
    onbellege gore secilmis yolu gecirir; onizleme ayni degeri gostermeli.
    """
    if settings.compute_provider == "local-docker":
        from app.compute.local_docker import container_hf_home

        return container_hf_home()
    return settings.hf_home


def _noted(code: str, message: str) -> dict[str, str]:
    """Ortam degiskeni notu: arayuz metni `note_code`'dan, `note` yedek."""
    return {"note": message, "note_code": code}


def container_environment(
    *, hf_token_configured: bool, hf_access: str = "download"
) -> list[dict[str, Any]]:
    """Konteynere gecirilecek ortam degiskenleri (degerler maskeli)."""
    from app.compute import egress

    scoped = settings.s3_credential_mode == "scoped"
    entries: list[dict[str, Any]] = [
        {"name": "RUN_ID", "value": "<run kimligi>", "secret": False},
        {"name": "JOB_ID", "value": "<job kimligi>", "secret": False},
        {"name": "WORKSPACE", "value": "/workspace", "secret": False},
        {"name": "PLATFORM_API_URL", "value": settings.platform_api_url, "secret": False},
        {
            "name": "PLATFORM_JOB_TOKEN",
            "value": None,
            "secret": True,
            **_noted("job_token", "Yalnizca bu run icin uretilen kisa omurlu token."),
        },
        {"name": "MLFLOW_TRACKING_URI", "value": settings.mlflow_tracking_uri, "secret": False},
        {"name": "MLFLOW_RUN_ID", "value": "<mlflow run kimligi>", "secret": False},
        {"name": "S3_ENDPOINT", "value": settings.s3_endpoint, "secret": False},
        {"name": "S3_BUCKET", "value": settings.s3_bucket_artifacts, "secret": False},
        {
            "name": "AWS_ACCESS_KEY_ID",
            "value": None,
            "secret": True,
            **(
                _noted(
                    "s3_scoped",
                    "Is basina gecici ve yalnizca bu isin onekine yetkili kimlik (MinIO STS).",
                )
                if scoped
                else _noted("s3_root", "MinIO root kimligi (S3_CREDENTIAL_MODE=root).")
            ),
        },
        {"name": "AWS_SECRET_ACCESS_KEY", "value": None, "secret": True},
        *([{"name": "AWS_SESSION_TOKEN", "value": None, "secret": True}] if scoped else []),
        {"name": "HF_HOME", "value": _container_hf_home(), "secret": False},
        {"name": "TOKENIZERS_PARALLELISM", "value": "false", "secret": False},
    ]
    # Ag cikisi kapaliyken saglayicilar bunlari gercekten gecirir
    # (egress.offline_environment); onizleme de ayni listeyi gosterir.
    for name, value in egress.offline_environment(settings.allow_training_egress).items():
        entries.append(
            {
                "name": name,
                "value": value,
                "secret": False,
                **_noted("hf_offline", "Ag cikisi kapali; model yalnizca onbellekten okunur."),
            }
        )
    # P8: token yalnizca kapali/ozel model indiren ise verilir.
    if hf_access == "none":
        entries.append(
            {
                "name": "HF_TOKEN",
                "value": None,
                "secret": True,
                **_noted(
                    "hf_token_not_needed",
                    "VERILMEZ: model herkese acik; is token'siz indirir.",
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
                    "Kapali/ozel model: indirme token'i (Ayarlar > Kimlik bilgileri) verilir.",
                )
                if hf_token_configured
                else _noted(
                    "hf_token_missing", "TANIMLI DEGIL — kapali (gated) modeller indirilemez."
                )
            ),
            "configured": hf_token_configured,
        }
    )
    return entries


def network_summary() -> dict[str, Any]:
    """Isin ag erisimi: gercek saglayicinin uyguladigi kuralla ayni.

    Eskiden sabit "ag erisimi acik; kapali mod uygulanmiyor" yaziyordu;
    ALLOW_TRAINING_EGRESS=false artik ag duzeyinde uygulaniyor (compute/egress).
    """
    if settings.allow_training_egress:
        return {
            "code": "egress_open",
            "message": (
                "Ag erisimi acik (ALLOW_TRAINING_EGRESS=true): model Hugging Face'ten "
                "indirilebilir."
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
            f"Ag cikisi kapali: is internete cikisi olmayan `{network}` aginda kosar; "
            "yalnizca MinIO, MLflow ve API'ye ulasir. Model paylasilan HF onbelleginden okunur."
        ),
        "detail": {"network": network},
    }


# Konteynerin cikis kodlari (training/common/reporter.py EXIT_*).
EXIT_CODES: dict[str, str] = {
    "0": "basari",
    "1": "genel hata",
    "2": "OOM",
    "3": "iptal (SIGTERM sonrasi temiz cikis)",
}

# (kod, yedek metin): arayuz `runPreviewText.<kod>`dan kurar.
PREVIEW_NOTES: tuple[tuple[str, str], ...] = (
    ("config_json_path", "Bu JSON, konteynerin icinde `/workspace/config.json` olarak yer alir."),
    (
        "placeholder_ids",
        "`run_id` ve `mlflow_run_id` kuyruga alinirken uretilir; burada yer tutucudur.",
    ),
    (
        "dataset_copy",
        "Veri seti dosyalari `/workspace/data` altina kopyalanir; split manifest'i "
        "platformda BIR KEZ hesaplanir, konteyner yalnizca uygular.",
    ),
    (
        "secrets_hidden",
        "Sir degerleri gosterilmez; yalnizca hangi degiskenin gecirildigi belirtilir.",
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
    """Arayuzdeki form icin, kuyruga alinmadan once uretilen tam onizleme.

    `raw_config`: istemcinin GONDERDIGI alanlar. Verilirse, gonderilmeyen
    `dataset_format` veri setinin kayitli formatiyla doldurulur - gercek
    kosuda (`create_job`) oldugu gibi.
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
            # Runner ile ayni ayrim: medya varliklari kopyalanir ama
            # dosya listesine tek tek yazilmaz.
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
        # Konteynere gidecek config de kaynagin adaptor ayarlarini tasir
        # (gercek is ile ayni kural: training_jobs.adopt_source_adapter).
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

    # Gercek is ile ayni karar (on-ucus ve is olusturma ayni fonksiyonu cagirir).
    from app.services import nodes, training_backend

    decision = training_backend.decide(
        template_key=template_key,
        config=config,
        node=await nodes.current_node(session),
        family=base_model_meta.get("family"),
    )
    training_backend.fill_backend_defaults(config, decision.backend)
    payload = build_container_payload(
        # Gercek kimlik kuyruga alinirken uretilir; onizlemede yer tutucu.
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

    workspace = f"{settings.host_workspace_root.rstrip('/')}/<run-kimligi>"
    network = network_summary()
    return {
        "config_json": payload,
        "container": {
            "image": training_backend.image_for(template_key, decision.backend),
            "entrypoint": spec.entrypoint,
            "requires_gpu": spec.requires_gpu,
            # Her egitim isi GPU kuyruguna alinir (POST /training/jobs ->
            # QUEUE_GPU); GPU gerektirmeyen sablon da orada sira bekler.
            # Onizleme eskiden `cpu` diyordu ve gercek kuyrukla celisiyordu (BUG-4).
            "queue": "gpu",
            "user": "trainer (uid 1000)",
            # Saglayicinin GERCEKTEN uyguladigi ag kurali (S14: yalitim
            # varmis gibi yazmak da, yokmus gibi yazmak da yanlis olur).
            # `network` eski bicim (yalnizca metin); `network_item` kodlu.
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
        # `notes` eski bicim; `note_items` ayni notlari ayni sirayla kodlu tasir.
        "notes": [message for _, message in PREVIEW_NOTES],
        "note_items": [{"code": code, "message": message} for code, message in PREVIEW_NOTES],
    }
