"""Export job'lari (Bolum 9).

Serving YOKTUR; model disa aktarilir ve indirilir. Export ayri bir job
tipidir, kuyruga girer ve API'yi bloklamaz.

Kuyruk secimi: CPU agirlikli adimlar `cpu` kuyrugunda; VRAM gerektiren
`merge` adimi `gpu` kuyrugunda calisir (Bolum 2.3).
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
from app.services import hub_publish
from app.services.credentials import hf_publish_token_configured
from app.services.quantization import GGUF_KEYS
from app.services.queue import QUEUE_CPU, QUEUE_GPU, container_queue
from app.services.retention import export_output_prefix

log = get_logger(__name__)

# Bu hedefler VRAM gerektirir (merge_and_unload, vLLM dry-run load).
GPU_TARGETS = {ExportTarget.MERGED_SAFETENSORS, ExportTarget.VLLM_READY}

# Egitilmis modelin export penceresinde varsayilan olarak sunulan turler.
GGUF_QUANTIZATIONS = ["F16", "Q8_0", "Q5_K_M", "Q4_K_M"]
# Secilebilen butun turler: kapasite listesindeki llama.cpp turleri. F32 yalnizca
# ara formattir; ternary TQ turleri yalnizca ternary egitilmis modellerde anlamlidir.
GGUF_EXPORT_KEYS = [key for key in GGUF_KEYS if key not in {"F32", "TQ1_0", "TQ2_0"}]
# llama-quantize bunlari onem matrisi (imatrix) olmadan uretmeyi reddeder.
GGUF_IMATRIX_REQUIRED = frozenset({"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S"})
# Donusumun ara dosyasi. Taban modeller BF16 yayinlanir (F16 tasabilir);
# CPU'da birlestirilen adapter'li model zaten float16'dir.
GGUF_OUTTYPES = ("bf16", "f16")
# Uretilen dosyalarin adi: `<onek>-Q4_K_M.gguf`.
GGUF_FILE_PREFIX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
# imatrix ve degerlendirme metni: veri setinden okunan parca sayisi ve boyu.
TEXT_SOURCE_DEFAULTS = {
    "imatrix": {"chunks": 200, "context": 512},
    "evaluation": {"chunks": 40, "context": 512},
}
CAUSAL_LM_TASKS = frozenset({"llm-sft", "llm-preference", "llm-pretrain"})

EXPORT_IMAGES = {
    ExportTarget.ADAPTER_ONLY: "akort/export-merge:1",
    ExportTarget.MERGED_SAFETENSORS: "akort/export-merge:1",
    ExportTarget.GGUF: "akort/export-gguf:1",
    ExportTarget.VLLM_READY: "akort/export-vllm-check:1",
    ExportTarget.OLLAMA_MODELFILE: "akort/export-gguf:1",
    ExportTarget.HF_HUB: "akort/export-hf-hub:1",
    # Merge imaji yeterli: paketleme yalnizca dosya kopyalama, hash ve
    # zip yapar. Yeni bir imaj, bakilacak yeni bir Dockerfile demektir.
    ExportTarget.BUNDLE_ZIP: "akort/export-merge:1",
}


def export_environment(target: ExportTarget) -> dict[str, str]:
    """Hedefe ozel ortam degiskenleri; konteynere de host surecine de gider.

    Hub yayini: Xet yukleme baglantisi sayisi sabitlenir (HUB_UPLOAD_CONCURRENCY,
    0 = hf_xet kendisi ayarlar). Degisken adi hf_xet 1.6 ve 1.8'de aynidir.
    """
    if target == ExportTarget.HF_HUB and settings.hub_upload_concurrency > 0:
        return {"HF_XET_FIXED_UPLOAD_CONCURRENCY": str(settings.hub_upload_concurrency)}
    return {}


def queue_for_target(target: ExportTarget) -> str:
    return QUEUE_GPU if target in GPU_TARGETS else container_queue(QUEUE_CPU)


# Adapter'i GEREKTIREN export hedefleri. `adapter-only` adapter'in
# kendisini paketler; `merged-safetensors` (ve ona bagli olanlar) adapter'i
# taban modele birlestirir. Tam model ureten bir sablonun ciktisinda ikisi
# de yapilamaz.
# llama.cpp'ye bagli hedefler. Konteyner yolunda llama.cpp imajla gelir;
# `local-process` yolunda host'ta nerede oldugu bildirilmek zorundadir.
LLAMA_CPP_TARGETS = frozenset(
    {
        ExportTarget.GGUF,
        ExportTarget.OLLAMA_MODELFILE,
    }
)


def assert_llama_cpp_available(target: ExportTarget) -> None:
    """GGUF kuyruga alinmadan once llama.cpp'nin yerini bildigimizden emin ol.

    Eskiden bu hedefler host yolunda hic calistirilamiyordu. Artik
    calisabiliyorlar, ama llama.cpp'nin NEREDE oldugu makineye gore degisir
    ve tahmin edilemez. Bildirilmemisse is kuyruga alinmaz; kullanici ne
    yapacagini burada ogrenir, konteyner logunda degil.
    """
    if target not in LLAMA_CPP_TARGETS:
        return
    if settings.compute_provider != "local-process":
        # Konteyner yolunda llama.cpp imajin icindedir.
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
            f"'{target}' hedefi llama.cpp gerektirir. Host uzerinde calisirken "
            f"su ayar(lar) tanimli olmali: {', '.join(missing)}. "
            "Kurulum: brew install llama.cpp ve llama.cpp deposunu klonlayin.",
            code="llama_cpp_not_configured",
            detail={"target": str(target), "missing": missing},
        )
    # Yolun GERCEKTEN var olup olmadigi burada DOGRULANAMAZ: bu kod API
    # konteynerinde kosar, yollar ise host'a aittir. Varlik kontrolu
    # `local_process` saglayicisinda, yani host uzerinde yapilir.


# Host yolunda (local-process) kosamayan hedeflerin nedeni. Eslemesi
# olmayan hedef eskiden 201 ile kuyruga aliniyor ve launch'ta
# `launch_failed` ile dusuyordu; GGUF icin olusturma aninda kapi vardi,
# vLLM icin yoktu.
HOST_UNSUPPORTED_REASONS: dict[ExportTarget, str] = {
    ExportTarget.VLLM_READY: (
        "vLLM yuklenebilirlik dogrulamasi CUDA gerektirir; bu kurulum export'lari "
        "host uzerinde (local-process) calistiriyor. Birlestirilmis model icin "
        "'merged-safetensors' hedefini kullanin; vLLM dogrulamasini CUDA'li bir "
        "makinede yapin."
    ),
}


def export_template_key(target: ExportTarget) -> str:
    return f"export-{target}"


def host_support(target: ExportTarget) -> tuple[bool, str | None]:
    """Hedef bu kurulumda (saglayicida) calistirilabilir mi? (evet/hayir, neden)."""
    if settings.compute_provider != "local-process":
        return True, None
    from app.compute.local_process import _TEMPLATE_DIRECTORIES

    if export_template_key(target) in _TEMPLATE_DIRECTORIES:
        return True, None
    return False, HOST_UNSUPPORTED_REASONS.get(
        target,
        f"'{target}' hedefi host uzerinde (local-process) calistirilamaz.",
    )


def assert_target_runs_here(target: ExportTarget) -> None:
    supported, reason = host_support(target)
    if not supported:
        raise ValidationError(
            str(reason),
            code="target_not_supported_on_host",
            detail={"target": str(target), "compute_provider": settings.compute_provider},
        )


# Adapter'i GEREKTIREN hedefler: ya adapter'in kendisini paketler ya da
# taban modele birlestirirler.
ADAPTER_DEPENDENT_TARGETS = frozenset(
    {
        ExportTarget.ADAPTER_ONLY,
        ExportTarget.MERGED_SAFETENSORS,
        ExportTarget.GGUF,
        ExportTarget.OLLAMA_MODELFILE,
        # vllm-ready de adapter'i taban modelle birlestirir (vllm_export ->
        # export_merged); listede yokken adapter'siz bir versiyon kuyruga
        # alinip konteynerde dusebilirdi.
        ExportTarget.VLLM_READY,
    }
)

# CAUSAL LM gerektiren hedefler. Betikler ciktiyi `AutoModelForCausalLM`
# ile yukler; BERT siniflandiricisi veya Whisper bu yoldan gecmez.
#
# `produces_adapter` tek basina YETMEZ: ASR sablonu adapter uretir ama
# causal LM degildir; GGUF hedefi de adapter listesinde HIC YOKTU ve bu
# yuzden bir text-classification modeli icin kuyruga alinip konteynerde
# "adapter_config.json yok" ile dusuyordu.
CAUSAL_LM_TARGETS = frozenset(
    {
        ExportTarget.MERGED_SAFETENSORS,
        ExportTarget.GGUF,
        ExportTarget.OLLAMA_MODELFILE,
        ExportTarget.VLLM_READY,
    }
)


async def source_template(session: AsyncSession, version: ModelVersion) -> Any | None:
    """Versiyonu ureten egitim sablonu (bilinmiyorsa None)."""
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
    """Hedef, bu versiyonu ureten sablonun ciktisina uyuyor mu?

    Eskiden uymayan bir hedef kuyruga aliniyor, konteyner
    "adapter_config.json yok" ile dusuyor ve kullanici `error_message`
    alaninda yalnizca genel bir mesaj goruyordu. Kontrol kosturucuda
    VARDI, olusturma yolunda YOKTU.
    """
    if target not in ADAPTER_DEPENDENT_TARGETS and target not in CAUSAL_LM_TARGETS:
        return
    spec = await source_template(session, version)
    if spec is None:
        return
    if target in ADAPTER_DEPENDENT_TARGETS and not spec.produces_adapter:
        raise ValidationError(
            f"'{target}' hedefi bir LoRA adapter'i gerektirir; '{spec.key}' sablonu "
            "tam model uretir. Model dosyalarini Dosyalar sekmesinden dogrudan "
            "indirebilirsiniz.",
            code="target_requires_adapter",
            detail={"target": str(target), "template_key": spec.key},
        )
    if target in CAUSAL_LM_TARGETS and not spec.produces_causal_lm:
        raise ValidationError(
            f"'{target}' hedefi bir causal LM (metin uretimi) modeli gerektirir; "
            f"'{spec.key}' sablonu '{spec.task_type}' modeli uretir. GGUF ve "
            "birlestirme yollari modeli `AutoModelForCausalLM` ile yukler.",
            code="target_requires_causal_lm",
            detail={"target": str(target), "template_key": spec.key},
        )


# Taban modeli yukleyen hedefler (training/export: merge_export, gguf_export, vllm_export).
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
        raise NotFoundError("Model versiyonu bulunamadi.")

    readiness = None
    if target == ExportTarget.HF_HUB:
        # Yayinlama geri alinamaz; kapilari tek yerde toplayan modul karar
        # verir ve HER SEYDEN ONCE: asagidaki genel denetimler (mock,
        # checkpoint) hazirlik listesinde de var. Onlar once calisinca
        # kullanici engelleri tek tek goruyor ve kapi bildirimi hic
        # uretilmiyordu.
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
            "Mock (DEMO) versiyonlar disa aktarilamaz.", code="mock_version_not_allowed"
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
            "Bu versiyonun kaynak checkpoint'i yok; export yapilamaz.",
            code="no_source_checkpoint",
        )
    checkpoint = (
        await session.execute(
            select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
        )
    ).scalar_one_or_none()
    if checkpoint is None or checkpoint.deleted_at is not None:
        raise ConflictError(
            "Kaynak checkpoint silinmis; export yapilamaz.", code="checkpoint_deleted"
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
    # Birlestiren hedefler taban modeli yukler; ag cikisi kapaliyken model
    # onbellekte yoksa is kuyruga girmez (adapter-only ve paket yuklemez).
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
            "Bu versiyon icin ayni hedefte calisan bir export zaten var.",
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
    """imatrix / degerlendirme veri setleri bu projede ve hazir mi?

    Metin isci tarafinda (export_runner) konteyner baslamadan okunur; burada
    yanlis proje ya da hazir olmayan versiyon kuyruga girmeden reddedilir.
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
                f"'{section}' veri seti versiyonu bu projede bulunamadi.",
                code="gguf_text_source_not_found",
                detail={"section": section},
            )
        if row[0].status != str(DatasetVersionStatus.READY):
            raise ConflictError(
                f"'{section}' veri seti versiyonu hazir degil ({row[0].status}).",
                code="gguf_text_source_not_ready",
                detail={"section": section, "status": row[0].status},
            )


def assert_base_model_exportable(base_model: BaseModelCatalog | None) -> BaseModelCatalog:
    """Egitimsiz GGUF donusumu icin taban model uygun mu?"""
    if base_model is None or not base_model.is_enabled:
        raise NotFoundError("Taban model bulunamadi.")
    if base_model.weights_format != "hf" or not (base_model.hf_id or base_model.local_path):
        raise ValidationError(
            "Yalnizca Hugging Face (safetensors) agirlikli modeller GGUF'a cevrilir; "
            "bu model zaten GGUF.",
            code="base_export_not_convertible",
        )
    if base_model.modality != "text" or not set(base_model.task_types or []) & CAUSAL_LM_TASKS:
        raise ValidationError(
            "Egitimsiz GGUF donusumu yalnizca metin ureten dil modelleri icindir.",
            code="base_export_not_causal_lm",
            detail={"task_types": list(base_model.task_types or [])},
        )
    return base_model


# Taban modelden (egitimsiz): GGUF uretilir ve tamamlanan GGUF serisi Hub'a yayinlanir.
BASE_MODEL_TARGETS_ALLOWED = (ExportTarget.GGUF, ExportTarget.HF_HUB)
# Yayin penceresinde duzenlenen model karti (README.md) icin ust sinir.
MAX_MODEL_CARD_CHARS = 200_000


async def _resolve_base_publish(
    session: AsyncSession,
    base_model: BaseModelCatalog,
    project_id: uuid.UUID,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Tamamlanmis bir GGUF serisinin (ayni model, ayni proje) Hub'a yayini."""
    if not await hf_publish_token_configured():
        raise ConflictError(
            "Yayin icin yazma yetkili bir Hugging Face token'i gerekir "
            "(Ayarlar > Kimlik bilgileri > yayin token'i).",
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
            "Yayinlanacak GGUF export'unu secin.", code="hub_source_export_not_found"
        ) from exc
    source = await session.get(ExportJob, source_id)
    if (
        source is None
        or source.project_id != project_id
        or source.base_model_id != base_model.id
        or source.target != str(ExportTarget.GGUF)
    ):
        raise NotFoundError(
            "Bu modelin bu projede boyle bir GGUF export'u yok.",
            code="hub_source_export_not_found",
        )
    if source.status != str(ExportStatus.COMPLETED):
        raise ConflictError(
            "Kaynak GGUF export'u henuz tamamlanmadi.",
            code="hub_source_not_ready",
            detail={"status": source.status},
        )
    card = str(config.get("model_card") or "").strip()
    if not card or len(card) > MAX_MODEL_CARD_CHARS:
        raise ValidationError(
            "Model karti (README.md) gerekli; lisans ve kisitlar agirliklarla birlikte gider.",
            code="hub_model_card_required",
            detail={"max_chars": MAX_MODEL_CARD_CHARS},
        )
    resolved["source_export_id"] = str(source.id)
    resolved["model_card"] = card
    # Kapi (gated) yalnizca herkese acik depoda anlamlidir: indiren kosullari kabul eder.
    resolved["gated"] = bool(config.get("gated", False)) and not resolved["private"]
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
    """Katalogdaki bir taban modeli egitim olmadan GGUF serisine cevirir ya da
    tamamlanan GGUF serisini Hugging Face Hub'a yayinlar."""
    if target not in BASE_MODEL_TARGETS_ALLOWED:
        raise ValidationError(
            "Taban modelden (egitimsiz) yalnizca GGUF uretilir ve yayinlanir.",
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
            "Bu taban model icin bu projede ayni hedefte calisan bir export zaten var.",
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
    """`BILGEM-AI/Bilge-9B-base` -> `Bilge-9B-base` (dosya adina uygun)."""
    name = (base_model.hf_id or base_model.display_name or "model").rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._") or "model"
    return cleaned[:100]


async def publish_readiness(
    session: AsyncSession, version: ModelVersion
) -> hub_publish.PublishReadiness:
    """Bir versiyonun Hub'a yayinlanmaya hazir olup olmadigini hesaplar."""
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

    # Yayin, terfiden AYRI bir yoldur: `validated` bir versiyon terfi
    # kapisindan hic gecmeden yayinlanabiliyordu. Kanit kapisi bu yolda
    # da uygulanir - bir yolda olan korumanin kardesinde olmamasi bu
    # depoda tekrar eden hata sinifidir.
    dossier_gate = dossier_service.gate(await dossier_service.build(session, version))

    # Tam model ureten bir sablonun (siniflandirici, Whisper tam ince ayar...)
    # checkpoint'inde adapter YOKTUR; 'adapter' kaynagi hazir gosterilirse
    # yayin konteynerde "adapter_config.json yok" ile duser.
    spec = await source_template(session, version)
    return hub_publish.evaluate_readiness(
        is_mock=version.is_mock,
        status=version.status,
        base_license=base_model.license if base_model else None,
        has_checkpoint=has_checkpoint,
        # P8: yayin AYRI yazma token'iyla yapilir; indirme token'i kullanilmaz.
        token_configured=await hf_publish_token_configured(),
        completed_export_targets=completed,
        dossier_gaps=dossier_gate["missing_items"],
        produces_adapter=None if spec is None else bool(spec.produces_adapter),
    )


def _text_source(section: str, value: Any) -> dict[str, Any]:
    """imatrix / degerlendirme metninin kaynagi: veri seti versiyonu + metin alani."""
    if not isinstance(value, dict) or not value.get("dataset_version_id"):
        raise ValidationError(
            f"'{section}' icin bir veri seti versiyonu secin.",
            code="gguf_text_source_invalid",
            detail={"section": section},
        )
    try:
        version_id = str(uuid.UUID(str(value["dataset_version_id"])))
    except ValueError as exc:
        raise ValidationError(
            f"'{section}' veri seti versiyonu gecersiz.",
            code="gguf_text_source_invalid",
            detail={"section": section},
        ) from exc
    defaults = TEXT_SOURCE_DEFAULTS[section]
    resolved: dict[str, Any] = {
        "dataset_version_id": version_id,
        "text_field": str(value.get("text_field") or "text").strip() or "text",
        # Ayni veri setinden kalibrasyon ve degerlendirme: ayri split'ler secilir.
        "split": None,
    }
    split = value.get("split")
    if split is not None:
        if not isinstance(split, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", split):
            raise ValidationError(
                f"'{section}.split' gecersiz.",
                code="gguf_text_source_invalid",
                detail={"section": section, "field": "split"},
            )
        resolved["split"] = split
    for key, low, high in (("chunks", 1, 2000), ("context", 128, 8192)):
        raw = value.get(key, defaults[key])
        if not isinstance(raw, int) or isinstance(raw, bool) or not low <= raw <= high:
            raise ValidationError(
                f"'{section}.{key}' {low} ile {high} arasinda bir tam sayi olmali.",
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
            f"Desteklenmeyen GGUF quantization: {', '.join(invalid)}",
            code="invalid_gguf_quantization",
            detail={"supported": GGUF_EXPORT_KEYS},
        )
    resolved["quantizations"] = requested
    outtype = str(resolved.get("outtype") or ("bf16" if from_base else "f16")).lower()
    if outtype not in GGUF_OUTTYPES:
        raise ValidationError(
            f"GGUF ara dosya tipi bf16 ya da f16 olmali: {outtype}",
            code="invalid_gguf_outtype",
            detail={"supported": list(GGUF_OUTTYPES)},
        )
    resolved["outtype"] = outtype
    prefix = resolved.get("file_prefix")
    if prefix is not None and not GGUF_FILE_PREFIX.match(str(prefix)):
        raise ValidationError(
            "Dosya adi oneki harf ya da rakamla baslamali; yalnizca harf, rakam, nokta, "
            "tire ve alt cizgi icerebilir (en fazla 100 karakter).",
            code="invalid_gguf_file_prefix",
        )
    for section in ("imatrix", "evaluation"):
        if resolved.get(section) is not None:
            resolved[section] = _text_source(section, resolved[section])
    needs = sorted(set(requested) & GGUF_IMATRIX_REQUIRED)
    if needs and not resolved.get("imatrix"):
        raise ValidationError(
            f"{', '.join(needs)} onem matrisi (imatrix) olmadan uretilemez; "
            "bir kalibrasyon veri seti secin ya da bu turleri cikarin.",
            code="gguf_imatrix_required",
            detail={"quantizations": needs},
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
    """Aktif bir Hub yayini bu export'un ciktisini kaynak olarak kullaniyor mu?

    `huggingface-hub` hedefi merged/GGUF kaynagini tamamlanmis bir export'un
    ciktisindan indirir; o sirada kaynak silinirse yayin yarida duser. Ayni
    kural, birlestirilmis modeli yukleyen cikarim oturumu icin de gecerli.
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
            "Bu export'un ciktisi calisan bir Hugging Face yayininin kaynagi; yayin "
            "bitmeden silinemez.",
            code="export_in_use",
        )


async def get_export(session: AsyncSession, export_id: uuid.UUID) -> ExportJob:
    job = (
        await session.execute(select(ExportJob).where(ExportJob.id == export_id))
    ).scalar_one_or_none()
    if job is None:
        raise NotFoundError("Export job'u bulunamadi.")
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
    """`project_ids`: erisim kapsami (None = daraltma yok, yalnizca yonetici)."""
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
    """Egitimsiz GGUF donusumu: checkpoint ve birlestirme yok, kaynak taban model."""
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
    """Hub yayini: kaynak GGUF export'unun dosyalari (tek tek akitilir) ve model karti."""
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
    """Export container'ina verilecek config.json icerigini uretir."""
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
            # Bellek defteri (services/admission) icin agirlik boyutu.
            "param_count": base_model.param_count if base_model else None,
        },
        "training_config": training_job.config_json,
        "source_run_id": str(run.id),
        "output_prefix": export_output_prefix(job).rstrip("/"),
    }

    if job.target in {str(ExportTarget.HF_HUB), str(ExportTarget.BUNDLE_ZIP)}:
        # Model card ve gorev tipi agirliklarla birlikte yolculuk eder.
        # Hub'a yayinda README.md olur; paketli arsivde MODEL_CARD.md.
        # Ikisinde de amac ayni: lisans ve kisitlar agirliklardan
        # ayrilmasin.
        from app.services.model_card import card_payload

        card = await card_payload(session, version)
        spec["model_card"] = card["effective_markdown"]
        spec["model_version"]["task_type"] = model.task_type
        spec["model_version"]["modality"] = model.modality
        spec["template_key"] = training_job.template_key

    if job.target == str(ExportTarget.BUNDLE_ZIP):
        # Metrikler pakete girer: agirliklari alan kisi, onlarin NE
        # kadar iyi oldugunu da gormeli.
        spec["metrics"] = dict(version.metrics_snapshot_json or {}) or dict(
            run.final_metrics_json or {}
        )

    if job.target == str(ExportTarget.HF_HUB):
        # Yuklenecek dosyalarin kaynagi: adapter dogrudan checkpoint'ten,
        # merged/gguf daha once tamamlanmis export'un ciktisindan gelir.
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
                    f"'{source}' kaynagi icin tamamlanmis bir export bulunamadi.",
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
    """Bolum 9.2: her export ciktisi icin zorunlu metadata ile kaydeder."""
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


# Metin butcesi: llama.cpp parca sayisi kadar pencere okur. Turkce/Ingilizce icin
# token basina ~4 karakter kaba bir ust tahmindir; iki kat pay birakilir.
CHARS_PER_TOKEN = 4
TEXT_BUDGET_FACTOR = 2
MAX_STAGED_CHARS = 64 * 1024 * 1024


def _row_text(value: Any) -> str:
    """Bir satirin metin alani: duz metin ya da sohbet mesajlarinin icerikleri."""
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
    """imatrix / degerlendirme metnini konteyner baslamadan calisma alanina yazar.

    Donen ozet (dosya, satir ve karakter sayisi, SHA-256) is tanimina girer ve
    kalite raporunda kalir: yayinda hangi metinle olculdugu belgelenir.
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
                f"'{section}' veri seti versiyonu bulunamadi.",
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
                f"'{section}' veri setinin '{source['text_field']}' alaninda metin yok.",
                code="gguf_text_source_empty",
                detail={"section": section, "field": source["text_field"]},
            )
        body = "\n\n".join(pieces)
        name = f"{section}.txt"
        # En fazla 64 MB: olay dongusu (isci heartbeat'i) beklemesin.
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
