"""Onceki bir versiyonun agirliklarindan baslama (SFT -> DPO).

SFT -> DPO, LLM hattinin standart adimidir ve platformda iki sablon da
vardi ama BIRLESTIRILEMIYORDU: egitim yalnizca katalogdaki bir taban
modelden baslayabiliyordu.

Bu, devam etmekten (resume) KASITLI olarak ayridir:

  - devam: AYNI sablon, egitim durumu (optimizer/scheduler/adim) geri
    yuklenir, kosu kaldigi yerden surer.
  - baslama: YALNIZCA agirliklar, optimizer sifirdan, adim 0, sablon
    farkli olabilir.

Ikisini tek alanda tutmak, "devam ediyorum" sanan kullaniciya sifirdan
egitim kosturmak olurdu.
"""

from __future__ import annotations

import ast
import inspect
import uuid
from pathlib import Path
from typing import Any

import pytest
from app.core.errors import ForbiddenError, ValidationError
from app.templates import all_templates, get_template

from .conftest import requires_docker

REPO = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.integration, requires_docker]


# --- Kural tek yerde mi ------------------------------------------------------


def test_the_chaining_rule_has_one_definition() -> None:
    """Ayni kosulu iki yerde yazmak bu projede defalarca ayrisma uretti."""
    source = (REPO / "backend/app/services/training_jobs.py").read_text(encoding="utf-8")
    assert "target.supports_init_from" in source
    assert "source.supports_init_from" in source
    # Ham kosul (produces_adapter and produces_causal_lm) servis ve API
    # katmaninda TEKRARLANMAMALI; yalnizca TemplateSpec icinde.
    for relative in ("backend/app/services/training_jobs.py", "backend/app/api/v1/training.py"):
        text = (REPO / relative).read_text(encoding="utf-8")
        assert "produces_adapter and" not in text, f"{relative}: kural tekrarlanmis"


def test_only_adapter_causal_lm_templates_chain() -> None:
    """LoRA adaptoru belirli bir mimarinin uzerine oturur."""
    chainable = {s.key for s in all_templates() if s.supports_init_from}
    assert chainable == {"llm-sft-lora", "llm-orpo-lora", "llm-continued-pretrain"}
    # Siniflandirma ve ASR zincirlenemez: adaptor tasisa bile causal LM degil.
    assert not get_template("asr-whisper-lora").supports_init_from
    assert not get_template("text-classification").supports_init_from


def test_the_api_exposes_the_capability() -> None:
    """Arayuz hangi sablonun zincirlendigini KENDI listelememelidir."""
    from app.schemas.training import TemplateOut

    assert "supports_init_from" in TemplateOut.model_fields
    page = (REPO / "frontend/src/pages/NewTrainingPage.tsx").read_text(encoding="utf-8")
    assert "template.supports_init_from" in page
    # Sablon anahtari arayuzde elle listelenmemis olmali.
    assert "llm-orpo-lora'" not in page.replace("useState('llm-sft-lora')", "")


# --- Dogrulama ---------------------------------------------------------------


async def _resolve(version_id: uuid.UUID, **kwargs: Any):
    from app.db.session import session_scope
    from app.services.training_jobs import resolve_init_from_version

    async with session_scope() as session:
        return await resolve_init_from_version(
            session,
            version_id,
            project_id=kwargs["project_id"],
            template_key=kwargs.get("template_key", "llm-orpo-lora"),
            base_model_id=kwargs.get("base_model_id"),
        )


async def _make_version(
    project_id: uuid.UUID,
    *,
    template_key: str = "llm-sft-lora",
    base_model_id: uuid.UUID | None = None,
    with_checkpoint: bool = True,
    is_mock: bool = False,
    config: dict[str, Any] | None = None,
):
    from app.db.session import session_scope
    from app.models.enums import JobStatus
    from app.models.model import FineTunedModel, ModelVersion
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"kaynak-{uuid.uuid4().hex[:6]}",
            template_key=template_key,
            base_model_id=base_model_id,
            config_json=config or {},
            status=str(JobStatus.COMPLETED),
            stage="done",
            provider_kind="mock",
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        checkpoint_id = None
        if with_checkpoint:
            checkpoint = Checkpoint(
                run_id=run.id,
                step=20,
                s3_prefix=f"runs/{run.id}/checkpoints/step-20",
                size_bytes=2048,
            )
            session.add(checkpoint)
            await session.flush()
            checkpoint_id = checkpoint.id
        model = FineTunedModel(
            project_id=project_id,
            name=f"model-{uuid.uuid4().hex[:6]}",
            task_type="llm-sft",
            modality="text",
            base_model_id=base_model_id,
        )
        session.add(model)
        await session.flush()
        version = ModelVersion(
            fine_tuned_model_id=model.id,
            version_no=1,
            source_run_id=run.id,
            source_checkpoint_id=checkpoint_id,
            status="draft",
            is_mock=is_mock,
        )
        session.add(version)
        await session.flush()
        return version.id


async def test_a_valid_chain_resolves_to_the_checkpoint(seeded: dict[str, Any]) -> None:
    version_id = await _make_version(seeded["project_id"])
    checkpoint, prefix = await _resolve(version_id, project_id=seeded["project_id"])
    assert checkpoint.step == 20
    assert prefix.endswith("step-20")


async def test_an_unsupported_target_template_is_refused(seeded: dict[str, Any]) -> None:
    version_id = await _make_version(seeded["project_id"])
    with pytest.raises(ValidationError) as error:
        await _resolve(
            version_id,
            project_id=seeded["project_id"],
            template_key="audio-classification",
        )
    assert error.value.code == "init_from_unsupported_template"


async def test_an_unsupported_source_template_is_refused(seeded: dict[str, Any]) -> None:
    """Siniflandirma checkpoint'i zincirlenebilir bir adaptor tasimaz."""
    version_id = await _make_version(seeded["project_id"], template_key="text-classification")
    with pytest.raises(ValidationError) as error:
        await _resolve(version_id, project_id=seeded["project_id"])
    assert error.value.code == "init_from_incompatible_source"


async def test_a_different_base_model_is_refused(seeded: dict[str, Any]) -> None:
    version_id = await _make_version(seeded["project_id"], base_model_id=seeded["base_model_id"])
    with pytest.raises(ValidationError) as error:
        await _resolve(version_id, project_id=seeded["project_id"], base_model_id=uuid.uuid4())
    assert error.value.code == "init_from_base_model_mismatch"


async def test_another_projects_version_is_refused(seeded: dict[str, Any]) -> None:
    version_id = await _make_version(seeded["project_id"])
    with pytest.raises(ForbiddenError) as error:
        await _resolve(version_id, project_id=uuid.uuid4())
    assert error.value.code == "init_from_other_project"


async def test_a_mock_version_is_refused(seeded: dict[str, Any]) -> None:
    """DEMO agirliklari gercek bir egitimden gelmiyor."""
    version_id = await _make_version(seeded["project_id"], is_mock=True)
    with pytest.raises(ValidationError) as error:
        await _resolve(version_id, project_id=seeded["project_id"])
    assert error.value.code == "init_from_mock_version"


async def test_a_version_without_weights_is_refused(seeded: dict[str, Any]) -> None:
    """Checkpoint'siz bir versiyondan baslamak, sessizce taban modelden
    baslamak olurdu - B1'in aynisi."""
    from app.core.errors import ConflictError

    version_id = await _make_version(seeded["project_id"], with_checkpoint=False)
    with pytest.raises(ConflictError):
        await _resolve(version_id, project_id=seeded["project_id"])


# --- Devam etmek ile karistirilmamali ----------------------------------------


def test_resume_and_init_from_cannot_be_combined() -> None:
    """Hangisinin kazandigini konteynere birakmak yanlis olurdu."""
    from app.services import training_jobs

    source = inspect.getsource(training_jobs.create_job)
    assert "resume_and_init_from_conflict" in source


def test_the_two_paths_are_different_fields() -> None:
    from app.models.training import TrainingJob

    assert hasattr(TrainingJob, "resume_from_checkpoint_id")
    assert hasattr(TrainingJob, "init_from_model_version_id")


def test_the_container_never_falls_back_silently() -> None:
    """Agirliklar ISTENIP indirilemezse hata atilmali.

    Sessizce sifirdan baslamak, kullanicinin zincirledigini sandigi
    egitimi bastan kosturmak olurdu.
    """
    helper = (REPO / "training/common/peft_init.py").read_text(encoding="utf-8")
    tree = ast.parse(helper)
    body = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "build_peft_model"
    )
    unparsed = "\n".join(ast.unparse(s) for s in body.body[1:])
    assert "raise RuntimeError" in unparsed
    assert "is_trainable=True" in unparsed, "adaptor dondurulmus yuklenirse egitim ogrenmez"


def test_all_three_templates_use_the_shared_helper() -> None:
    """Kopyalamak yerine ortak modul: ayni sozlesme uc yerde tutulmaz."""
    for directory in ("llm_sft_lora", "llm_orpo_lora", "llm_continued_pretrain"):
        script = (REPO / "training" / directory / "train.py").read_text(encoding="utf-8")
        assert "from common.peft_init import build_peft_model" in script
        assert "build_peft_model(" in script
        assert "get_peft_model(model" not in script, f"{directory}: yerel kopya kalmis"


# --- Adaptor ayarlari kaynaktan gelir ----------------------------------------


SOURCE_ADAPTER = {
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.1,
    "target_modules_preset": "attention",
    "target_modules": [],
    "modules_to_save": [],
}


async def _preflight(project_id: uuid.UUID, version_id: uuid.UUID, config: dict[str, Any]):
    from app.db.session import session_scope
    from app.schemas.training import PreflightRequest
    from app.services.training_jobs import preflight

    async with session_scope() as session:
        return await preflight(
            session,
            PreflightRequest(
                project_id=project_id,
                template_key="llm-orpo-lora",
                config=config,
                init_from_model_version_id=version_id,
            ),
        )


async def test_the_source_adapter_settings_replace_the_form_values(
    seeded: dict[str, Any],
) -> None:
    """Formdaki LoRA alanlari is kaydina yaziliyor ama konteynerde uygulanmiyordu."""
    version_id = await _make_version(seeded["project_id"], config=SOURCE_ADAPTER)
    result = await _preflight(
        seeded["project_id"], version_id, {"lora_r": 64, "lora_alpha": 128, "learning_rate": 1e-5}
    )
    resolved = result.resolved_config
    for field, value in SOURCE_ADAPTER.items():
        assert resolved[field] == value, field
    assert resolved["learning_rate"] == 1e-5, "adaptor disindaki alanlar formdan"
    note = next(issue for issue in result.issues if issue.code == "init_from_adapter_settings")
    assert note.severity == "info"
    assert note.detail["fields"] == {
        "lora_r": {"requested": 64, "used": 8},
        "lora_alpha": {"requested": 128, "used": 16},
    }


async def test_untouched_adapter_fields_are_taken_silently(seeded: dict[str, Any]) -> None:
    version_id = await _make_version(seeded["project_id"], config=SOURCE_ADAPTER)
    result = await _preflight(seeded["project_id"], version_id, {})
    assert result.resolved_config["lora_r"] == 8
    assert "init_from_adapter_settings" not in {issue.code for issue in result.issues}


async def test_the_job_record_carries_the_source_adapter_settings(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """On-ucus kaynagin adaptorunu gosteriyordu ama is kaydina formdaki LoRA yaziliyordu."""
    from app.db.session import session_scope
    from app.models.training import TrainingJob
    from sqlalchemy import select

    from .test_api_training import _ready_dataset, preview_fingerprint

    project_id = str(seeded["project_id"])
    base_model_id = str(seeded["base_model_id"])
    dataset_version_id = await _ready_dataset(client, researcher_headers, project_id)
    source_id = await _make_version(
        seeded["project_id"], base_model_id=seeded["base_model_id"], config=SOURCE_ADAPTER
    )
    config = {"max_seq_length": 512, "num_epochs": 1, "lora_r": 64, "lora_alpha": 128}
    response = await client.post(
        "/api/v1/training/jobs",
        json={
            "project_id": project_id,
            "name": f"zincir-{uuid.uuid4().hex[:6]}",
            "template_key": "llm-sft-lora",
            "config": config,
            "dataset_version_id": dataset_version_id,
            "base_model_id": base_model_id,
            "init_from_model_version_id": str(source_id),
            "tokenization_preview_fingerprint": preview_fingerprint(
                config, dataset_version_id, base_model_id
            ),
        },
        headers=researcher_headers,
    )
    assert response.status_code == 201, response.text
    async with session_scope() as session:
        job = (
            await session.execute(
                select(TrainingJob).where(TrainingJob.id == uuid.UUID(response.json()["id"]))
            )
        ).scalar_one()
    for field, value in SOURCE_ADAPTER.items():
        assert job.config_json[field] == value, field
    assert job.config_json["num_epochs"] == 1, "adaptor disindaki alanlar formdan"


async def test_an_invalid_source_keeps_its_own_error_code(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Kaynak on-ucustan once denetlenir; istemci genel `preflight_failed` gormez."""
    from .test_api_training import _ready_dataset, preview_fingerprint

    project_id = str(seeded["project_id"])
    base_model_id = str(seeded["base_model_id"])
    dataset_version_id = await _ready_dataset(client, researcher_headers, project_id)
    config = {"max_seq_length": 512, "num_epochs": 1}
    response = await client.post(
        "/api/v1/training/jobs",
        json={
            "project_id": project_id,
            "name": f"zincir-{uuid.uuid4().hex[:6]}",
            "template_key": "llm-sft-lora",
            "config": config,
            "dataset_version_id": dataset_version_id,
            "base_model_id": base_model_id,
            "init_from_model_version_id": str(uuid.uuid4()),
            "tokenization_preview_fingerprint": preview_fingerprint(
                config, dataset_version_id, base_model_id
            ),
        },
        headers=researcher_headers,
    )
    assert response.status_code == 404, response.text
    assert response.json()["code"] == "model_version_not_found"
