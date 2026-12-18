"""Demo datasets, a sample mock run and an evaluation set (Section 16).

Demo data is produced with `scripts/generate_demo_datasets.py`,
`scripts/generate_demo_datasets_v2.py` and `scripts/generate_demo_audio.py`; the
sample run is built from the REAL event stream in
`training/fixtures/llm-sft-lora.jsonl` and marked `is_mock=true`.
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import get_logger
from app.core.paths import demo_data_dir, fixture_dir
from app.db.base import utcnow
from app.models.dataset import Dataset, DatasetVersion
from app.models.enums import (
    DataClassification,
    DatasetFileRole,
    DatasetFormat,
    JobStatus,
    Modality,
    ModelVersionStatus,
    TaskType,
    TrainingStage,
)
from app.models.evaluation import EvaluationSuite
from app.models.identity import Project, User
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Artifact, Checkpoint
from app.models.training import JobEvent, TrainingJob, TrainingLog, TrainingMetric, TrainingRun
from app.schemas.dataset import DatasetCreate
from app.services import storage
from app.services.dataset_pipeline import process_version
from app.services.datasets import create_dataset, upload_single_file
from app.services.events import samples_artifact_name

log = get_logger(__name__)

DEMO_DATA_DIR = demo_data_dir()
FIXTURE_DIR = fixture_dir()

# Demo records are found by NAME on every seed run (RUN_SEED). Installations seeded
# earlier carry earlier names (first Turkish, then a few English names that changed
# since); `legacy_names` and the LEGACY_* constants keep the seed from creating a
# second copy there. An existing record is never renamed or refilled: an older
# install keeps the demo content it was seeded with, new installs get this content.
#
# The demo content is English, with ONE deliberate exception that shows multilingual
# support: the ASR sample is Turkish speech and is labelled as such.
DEMO_DATASETS: list[dict[str, Any]] = [
    {
        "name": "Cybersecurity Log Classification",
        "legacy_names": ("Siber Guvenlik Log Siniflandirma",),
        "file": "cyber_logs_classification.jsonl",
        "task_type": TaskType.TEXT_CLASSIFICATION,
        "dataset_format": DatasetFormat.TEXT_CLASSIFICATION,
        "description": (
            "Sample dataset built from web server and SSH logs, labelled by attack "
            "type. The class distribution is deliberately imbalanced."
        ),
        "stratify_by": "label",
    },
    {
        "name": "Cybersecurity SFT (instruction)",
        "legacy_names": ("Siber Guvenlik SFT (instruction)",),
        "file": "cyber_sft_instruction.jsonl",
        "task_type": TaskType.LLM_SFT,
        "dataset_format": DatasetFormat.INSTRUCTION,
        "description": "Instruction/response pairs for a SOC analyst assistant.",
        "stratify_by": None,
    },
    {
        "name": "Cybersecurity Embedding Triplets",
        "legacy_names": ("Siber Guvenlik Embedding Ucluleri",),
        "file": "cyber_embedding_triplets.jsonl",
        "task_type": TaskType.EMBEDDING,
        "dataset_format": DatasetFormat.EMBEDDING_TRIPLET,
        "description": "Triplets that pull together logs of the same attack type.",
        "stratify_by": None,
    },
    {
        "name": "SOC Preference Data (ORPO/DPO)",
        "legacy_names": ("SOC Tercih Verisi (ORPO/DPO)",),
        "file": "soc_preference.jsonl",
        "task_type": TaskType.LLM_PREFERENCE,
        "dataset_format": DatasetFormat.PREFERENCE,
        "modality": Modality.TEXT,
        "description": (
            "Pairs of correct and misleading answers to the same incident. Length "
            "bias was balanced on purpose: the difference is in the content, not the "
            "length."
        ),
        "stratify_by": None,
    },
    {
        "name": "Security Corpus (continued pretraining)",
        "legacy_names": ("Guvenlik Korpusu (devam egitimi)",),
        "file": "security_corpus_raw_text.jsonl",
        "task_type": TaskType.LLM_PRETRAIN,
        "dataset_format": DatasetFormat.RAW_TEXT,
        "modality": Modality.TEXT,
        "description": (
            "A ~500k-character domain corpus of vulnerability advisories and "
            "hardening notes. It is not instruction data; every token goes into the "
            "loss."
        ),
        "stratify_by": None,
    },
    {
        "name": "Security Entity Recognition (NER)",
        "legacy_names": ("Guvenlik Varlik Tanima (NER)",),
        "file": "security_ner.jsonl",
        "task_type": TaskType.TOKEN_CLASSIFICATION,
        "dataset_format": DatasetFormat.TOKEN_CLASSIFICATION,
        "modality": Modality.TEXT,
        "description": (
            "IP, CVE, HOST, USER, FILE, PORT and MALWARE entities labelled with the "
            "BIO scheme. Multi-word entities (for example 'Cobalt Strike') carry the "
            "B-/I- chain."
        ),
        "stratify_by": None,
    },
    {
        "name": "Security Knowledge Base (reranking)",
        "legacy_names": ("Guvenlik Bilgi Bankasi (yeniden siralama)",),
        "file": "security_kb_rerank.jsonl",
        "task_type": TaskType.RERANKING,
        "dataset_format": DatasetFormat.RERANK_PAIR,
        "modality": Modality.TEXT,
        "description": (
            "15 queries, 2 relevant and 4 irrelevant documents per query. Graded "
            "labels (1.0 / 0.6 / 0.0) make the nDCG computation meaningful."
        ),
        "stratify_by": None,
    },
    {
        "name": "UI Screenshot Classification",
        "legacy_names": ("Arayuz Ekran Goruntusu Siniflandirma",),
        "file": "ui_screenshots.jsonl",
        "task_type": TaskType.IMAGE_CLASSIFICATION,
        "dataset_format": DatasetFormat.IMAGE_CLASSIFICATION,
        "modality": Modality.IMAGE,
        "description": (
            "240 synthetic 64x64 screenshots in four classes. The patterns are "
            "structurally separable; the point is to show that the image pipeline "
            "works end to end."
        ),
        "stratify_by": "label",
        "assets": "screenshots",
    },
    {
        "name": "SOC Triage Dialogues (messages)",
        "legacy_names": ("SOC Triyaj Diyaloglari (messages)",),
        "file": "soc_triage_messages.jsonl",
        "task_type": TaskType.LLM_SFT,
        "dataset_format": DatasetFormat.MESSAGES,
        "modality": Modality.TEXT,
        "description": (
            "150 multi-turn SOC triage dialogues. The `instruction` format is one "
            "question, one answer; the `messages` format exists for MULTI-TURN "
            "conversations, and the data was generated that way (4-7 messages). Two "
            "thirds of the rows have a system message, one third do not."
        ),
        "stratify_by": None,
    },
    {
        "name": "Incident Response Steps (sharegpt)",
        "legacy_names": ("Olay Mudahale Adimlari (sharegpt)",),
        "file": "incident_response_sharegpt.jsonl",
        "task_type": TaskType.LLM_SFT,
        "dataset_format": DatasetFormat.SHAREGPT,
        "modality": Modality.TEXT,
        "description": (
            "120 incident response dialogues in ShareGPT form (`conversations`, "
            "`from`/`value`). The content is deliberately DIFFERENT from the triage "
            "dataset: each dataset makes sense on its own, and the format conversion "
            "is not tested on memorized content."
        ),
        "stratify_by": None,
    },
    {
        "name": "Turkish Spoken SOC Reports (ASR sample)",
        "legacy_names": ("Security Spoken Reports (ASR)", "Guvenlik Sesli Rapor (ASR)"),
        "file": "security_asr_manifest.jsonl",
        "task_type": TaskType.ASR,
        "dataset_format": DatasetFormat.ASR_MANIFEST,
        "modality": Modality.AUDIO,
        "description": (
            "The demo's one non-English dataset, here to show multilingual support: "
            "15 SOC reporting sentences in TURKISH, each spoken at three speeds - 45 "
            "recordings, 131 seconds in total. The manifest's `language` field is "
            "`tr`. The audio is real synthesized speech (espeak-ng, Turkish voice) and "
            "the `text` field holds what the audio actually says. There is a single "
            "speaker and the corpus is small - the point is to show that the ASR "
            "pipeline works end to end."
        ),
        "stratify_by": None,
        "assets": "audio",
        "tags": ["turkish"],
    },
    {
        "name": "Security Spoken Alert Classification",
        "legacy_names": ("Guvenlik Sesli Uyari Siniflandirma",),
        "file": "security_alert_audio.jsonl",
        "task_type": TaskType.AUDIO_CLASSIFICATION,
        "dataset_format": DatasetFormat.AUDIO_CLASSIFICATION,
        "modality": Modality.AUDIO,
        "description": (
            "Spoken English alerts in four severities (critical, warning, info, "
            "resolved), 12 recordings per class. Each class has FOUR DIFFERENT "
            "sentences spoken at three speeds; with a single repeated sentence the "
            "model could learn nothing but memorization."
        ),
        "stratify_by": "label",
        "assets": "audio",
    },
    {
        "name": "Network Flow Attack Detection (tabular)",
        "legacy_names": ("Ag Akisi Saldiri Tespiti (tablo)",),
        "file": "network_flows_tabular.jsonl",
        "task_type": TaskType.TABULAR_CLASSIFICATION,
        "dataset_format": DatasetFormat.TABULAR,
        "modality": Modality.TABULAR,
        "description": (
            "900 network flow records: 11 features, 4 classes. The class distribution "
            "is realistically imbalanced (benign 73%, exfiltration 4%) and contains "
            "missing values."
        ),
        "stratify_by": "label",
    },
]


# The mock run replays a recording made on the instruction dataset, and the gold set
# scores the log classifier: both are tied to their dataset by file, not by task type
# (three demo datasets share the `llm-sft` task type).
MOCK_RUN_DATASET_FILE = "cyber_sft_instruction.jsonl"
GOLD_SUITE_DATASET_FILE = "cyber_logs_classification.jsonl"

GOLD_SUITE_NAME = "Gold set - log classification"
LEGACY_GOLD_SUITE_NAME = "Gold set - log siniflandirma"
DEMO_RUN_NAME = "DEMO - QLoRA sample run"
LEGACY_DEMO_RUN_NAME = "DEMO - QLoRA ornek run"


async def seed_demo_data(session: AsyncSession, *, project: Project, admin: User) -> None:
    if DEMO_DATA_DIR is None or not DEMO_DATA_DIR.exists():
        log.warning("seed.demo_data_missing", path=str(DEMO_DATA_DIR))
        return

    versions: dict[str, DatasetVersion] = {}  # by demo file name
    for spec in DEMO_DATASETS:
        source = DEMO_DATA_DIR / str(spec["file"])
        if not source.exists():
            log.warning("seed.demo_file_missing", file=str(source))
            continue

        existing = (
            await session.execute(
                select(Dataset)
                .where(
                    Dataset.project_id == project.id,
                    Dataset.name.in_((spec["name"], *spec["legacy_names"])),
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if existing is not None:
            latest = (
                await session.execute(
                    select(DatasetVersion)
                    .where(DatasetVersion.dataset_id == existing.id)
                    .order_by(DatasetVersion.version_no.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            if latest is not None:
                versions[str(spec["file"])] = latest
            continue

        dataset, version = await create_dataset(
            session,
            DatasetCreate(
                project_id=project.id,
                name=str(spec["name"]),
                description=str(spec["description"]),
                modality=spec.get("modality", Modality.TEXT),
                task_type=spec["task_type"],
                dataset_format=spec["dataset_format"],
                license="CC-BY-4.0 (synthetic demo data)",
                tags=["demo", "cybersecurity", *spec.get("tags", [])],
                classification=DataClassification.INTERNAL,
                retention_note="Synthetic demo data; contains no real records.",
                deidentified=True,
            ),
            user_id=admin.id,
        )
        await upload_single_file(
            session,
            dataset,
            version,
            filename=str(spec["file"]),
            role=DatasetFileRole.RAW,
            content=source.read_bytes(),
        )
        # For image/audio datasets the media files are uploaded too. The platform
        # copies them FLAT under /workspace/data; that is why the `image_path` values
        # in the JSONL are plain file names too.
        asset_dir = spec.get("assets")
        if asset_dir:
            assets = sorted((DEMO_DATA_DIR / str(asset_dir)).glob("*"))
            for asset in assets:
                if asset.is_file():
                    await upload_single_file(
                        session,
                        dataset,
                        version,
                        filename=asset.name,
                        role=DatasetFileRole.ASSET,
                        content=asset.read_bytes(),
                    )
            log.info("seed.assets_uploaded", dataset=spec["name"], count=len(assets))

        version.split_config_json = {
            "train_ratio": 0.8,
            "validation_ratio": 0.1,
            "test_ratio": 0.1,
            "seed": 42,
            "stratify_by": spec["stratify_by"],
            "group_by": None,
            "leakage_threshold": 0.8,
        }
        version.status = "validating"
        await session.flush()
        await session.commit()

        result = await process_version(version.id)
        log.info("seed.dataset_processed", name=spec["name"], **{"status": result.get("status")})
        await session.refresh(version)
        versions[str(spec["file"])] = version

    sft_version = versions.get(MOCK_RUN_DATASET_FILE)
    classification_version = versions.get(GOLD_SUITE_DATASET_FILE)

    if classification_version is not None:
        await _seed_evaluation_suite(session, project, classification_version, admin)
    if sft_version is not None:
        await _seed_mock_run(session, project, sft_version, admin)


async def _seed_evaluation_suite(
    session: AsyncSession, project: Project, version: DatasetVersion, admin: User
) -> None:
    existing = (
        await session.execute(
            select(EvaluationSuite)
            .where(
                EvaluationSuite.project_id == project.id,
                EvaluationSuite.name.in_((GOLD_SUITE_NAME, LEGACY_GOLD_SUITE_NAME)),
            )
            .limit(1)
        )
    ).scalar_one_or_none()
    if existing is not None:
        return
    # If the project already has another gold set, this set does not become gold (one
    # gold per project; the database enforces it too). The seed never creates a second gold.
    has_gold = (
        await session.execute(
            select(EvaluationSuite.id).where(
                EvaluationSuite.project_id == project.id, EvaluationSuite.is_gold.is_(True)
            )
        )
    ).first() is not None
    session.add(
        EvaluationSuite(
            project_id=project.id,
            name=GOLD_SUITE_NAME,
            description=(
                "Reference set used by the promotion gate. In cybersecurity, PR-AUC and "
                "FPR at a fixed TPR are the primary indicators."
            ),
            modality=str(Modality.TEXT),
            task_type=str(TaskType.TEXT_CLASSIFICATION),
            dataset_version_id=version.id,
            metric_config_json={
                "primary_metric": "f1_macro",
                "split": "test",
                "baseline": "majority",
                "tpr_operating_points": [0.90, 0.95, 0.99],
                "error_analysis_top_n": 50,
            },
            is_gold=not has_gold,
            created_by_id=admin.id,
        )
    )
    await session.flush()


async def _seed_mock_run(
    session: AsyncSession, project: Project, version: DatasetVersion, admin: User
) -> None:
    """Creates a completed DEMO run from the real event stream in the fixture."""
    fixture = (FIXTURE_DIR / "llm-sft-lora.jsonl") if FIXTURE_DIR else None
    if fixture is None or not fixture.exists():
        log.warning("seed.fixture_missing", path=str(fixture))
        return

    existing = (
        await session.execute(
            select(TrainingJob)
            .where(
                TrainingJob.project_id == project.id,
                TrainingJob.name.in_((DEMO_RUN_NAME, LEGACY_DEMO_RUN_NAME)),
            )
            .limit(1)
        )
    ).scalar_one_or_none()
    if existing is not None:
        return

    base_model = (
        await session.execute(
            select(BaseModelCatalog).where(BaseModelCatalog.key == "qwen2.5-1.5b-instruct")
        )
    ).scalar_one_or_none()

    model = FineTunedModel(
        project_id=project.id,
        name="SOC Assistant (DEMO)",
        description="Sample model produced by the mock provider. It cannot be promoted.",
        base_model_id=base_model.id if base_model else None,
        task_type=str(TaskType.LLM_SFT),
        modality=str(Modality.TEXT),
        created_by_id=admin.id,
    )
    session.add(model)
    await session.flush()

    events = [
        json.loads(line)
        for line in fixture.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    duration = int(events[-1].get("_t", 0)) if events else 0
    started = utcnow() - timedelta(seconds=duration + 120)

    config = {
        "dataset_format": "instruction",
        "max_seq_length": 1024,
        "chat_template_source": "base_model",
        "train_on_completions_only": True,
        "padding_side": "right",
        "num_epochs": 3.0,
        "learning_rate": 0.0002,
        "lr_scheduler": "cosine",
        "warmup_ratio": 0.03,
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "bf16": True,
        "quantization": "4bit-nf4",
        "optim": "paged_adamw_8bit",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules_preset": "attention+mlp",
        "seed": 42,
        "eval_every_n_steps": 40,
        "save_every_n_steps": 60,
        "sample_every_n_steps": 60,
        "retention": {"keep_best_n": 1, "keep_last_n": 2},
        "max_vram_mb": settings.gpu_vram_total_mb,
    }

    job = TrainingJob(
        project_id=project.id,
        name=DEMO_RUN_NAME,
        template_key="llm-sft-lora",
        template_version="1",
        config_json=config,
        dataset_version_id=version.id,
        base_model_id=base_model.id if base_model else None,
        fine_tuned_model_id=model.id,
        status=str(JobStatus.COMPLETED),
        stage=str(TrainingStage.DONE),
        queued_at=started - timedelta(seconds=30),
        started_at=started,
        finished_at=started + timedelta(seconds=duration),
        estimated_vram_mb=3974,
        vram_estimate_json={
            "total_mb": 3974,
            "capacity_mb": settings.gpu_vram_total_mb,
            "zone": "green",
            "method": "calibrated",
        },
        provider_kind="mock",
        is_mock=True,
        tags=["demo"],
        created_by_id=admin.id,
    )
    session.add(job)
    await session.flush()

    run = TrainingRun(
        job_id=job.id,
        project_id=project.id,
        mlflow_run_id=None,
        seed=42,
        is_mock=True,
        duration_seconds=duration,
        last_heartbeat_at=started + timedelta(seconds=duration),
        peak_vram_mb=4032,
        avg_gpu_utilization=91.4,
    )
    session.add(run)
    await session.flush()

    metrics: dict[str, float] = {}
    total_steps = 0
    sequence = 0
    checkpoints: list[Checkpoint] = []

    for event in events:
        offset = timedelta(seconds=float(event.get("_t", 0)))
        timestamp = started + offset
        event_type = event.get("type")

        if event_type == "metric":
            session.add(
                TrainingMetric(
                    run_id=run.id,
                    step=int(event.get("step", 0)),
                    key=str(event["key"]),
                    value=float(event["value"]),
                    ts=timestamp,
                )
            )
            metrics[str(event["key"])] = float(event["value"])
        elif event_type == "progress":
            total_steps = int(event.get("total_steps") or total_steps)
            run.current_step = int(event.get("step", run.current_step))
            run.current_epoch = float(event.get("epoch", run.current_epoch))
            run.throughput_json = event.get("throughput") or {}
        elif event_type == "log":
            sequence += 1
            session.add(
                TrainingLog(
                    run_id=run.id,
                    ts=timestamp,
                    level=str(event.get("level", "INFO")),
                    message=str(event.get("message", "")),
                    seq=sequence,
                )
            )
        elif event_type == "checkpoint":
            step = int(event.get("step", 0))
            prefix = f"runs/{run.id}/checkpoints/step-{step}"
            await storage.put_bytes(
                settings.s3_bucket_artifacts,
                f"{prefix}/manifest.json",
                json.dumps(
                    {"step": step, "is_mock": True, "note": "DEMO checkpoint"},
                    ensure_ascii=False,
                ).encode(),
                content_type="application/json",
            )
            checkpoint = Checkpoint(
                run_id=run.id,
                step=step,
                s3_prefix=prefix,
                size_bytes=int(event.get("size_bytes", 0)),
                metric_key=event.get("metric_key"),
                metric_value=event.get("metric_value"),
                manifest_json={"is_mock": True},
            )
            session.add(checkpoint)
            checkpoints.append(checkpoint)
        elif event_type == "sample_generation":
            step = int(event.get("step", 0))
            samples = event.get("samples") or []
            key = f"runs/{run.id}/samples/step-{step}.jsonl"
            await storage.put_bytes(
                settings.s3_bucket_artifacts,
                key,
                (
                    "\n".join(
                        json.dumps({"step": step, **sample}, ensure_ascii=False)
                        for sample in samples
                    )
                    + "\n"
                ).encode(),
                content_type="application/x-ndjson",
            )
            session.add(
                Artifact(
                    run_id=run.id,
                    type="samples",
                    name=samples_artifact_name(step),
                    s3_key=key,
                    bucket=settings.s3_bucket_artifacts,
                    size_bytes=0,
                    metadata_json={"step": step, "count": len(samples)},
                )
            )
        if event_type in {"checkpoint", "stage", "error", "warning"}:
            session.add(
                JobEvent(
                    job_id=job.id,
                    run_id=run.id,
                    ts=timestamp,
                    type=str(event_type),
                    payload_json={k: v for k, v in event.items() if not k.startswith("_")},
                )
            )

    await session.flush()

    if checkpoints:
        best = min(checkpoints, key=lambda c: float(c.metric_value or 1e9))
        best.is_best = True
        run.best_checkpoint_id = best.id
    run.total_steps = total_steps
    run.final_metrics_json = metrics
    await session.flush()

    session.add(
        ModelVersion(
            fine_tuned_model_id=model.id,
            version_no=1,
            source_run_id=run.id,
            source_checkpoint_id=run.best_checkpoint_id,
            status=str(ModelVersionStatus.DRAFT),
            metrics_snapshot_json=metrics,
            is_mock=True,
            notes="Derived from a mock run; it cannot be promoted to the registry.",
        )
    )
    await session.flush()
    log.info("seed.mock_run_created", run_id=str(run.id), events=len(events))
