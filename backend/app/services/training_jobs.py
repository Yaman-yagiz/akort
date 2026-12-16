"""Egitim job'i olusturma, on-ucus kontrolu ve yasam dongusu."""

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

# Etkin modaliteler. Ses Faz 7'de, gorsel ve tablo Faz 9'da acildi.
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
    """Cikis katmani (`lm_head`) adaptorle ya da `modules_to_save` ile egitiliyor mu.

    Oyleyse parcali kayip uygulanmaz (training/common/chunked_loss.py): tam
    logit tahmini gecerlidir.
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
    """Egitimde GERCEKTEN kullanilan satir sayisi: yalnizca train bolumu.

    Adim tahmini eskiden versiyonun TOPLAM satir sayisini (validation ve
    test dahil) kullaniyordu; `max_steps` verilmemis bir kosuda tahmin
    ~%25 fazla cikiyor, ETA ve ilerleme cubugu buna gore yaniliyordu.
    Bolum sayilari biliniyorsa train kullanilir; bilinmiyorsa toplam
    (eski davranis) - uydurma bir oran uygulanmaz.
    """
    counts = ((version.stats_json or {}).get("split") or {}).get("counts") or {}
    train = counts.get("train")
    if isinstance(train, int) and not isinstance(train, bool) and train > 0:
        return train
    return int(version.row_count or 0)


# Bir sablonun config'inde `dataset_format` alani varsa (SFT) ve istemci
# bu alani GONDERMEDIYSE, deger veri setinin KAYITLI formatindan gelir.
def resolve_dataset_format(
    spec: Any, raw_config: dict[str, Any], resolved: dict[str, Any], dataset_format: str
) -> None:
    """Config'teki `dataset_format`i veri setinin kayitli formatina baglar.

    Canli yasandi (BUG-22): `messages` bicimli bir veri seti, varsayilan
    config (`dataset_format="instruction"`) ile on-ucustan geciyordu;
    egitim betigi satirlari `instruction` diye okuyup BOS istem/yanitlarla
    egitiyordu. Veri setinin formati dogrulamada bir kez belirlenmistir ve
    tek dogru kaynaktir: istemci alani hic gondermediyse o kullanilir.
    Istemci ACIKCA farkli bir deger gonderdiyse on-ucus bunu hata olarak
    bildirir (`dataset_format_config_mismatch`); sessizce duzeltilmez.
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
    """Ham istek config'inden, onizleme ucunun uretecegi parmak izi.

    Onizleme ucu ile `create_job` ayni cozumlemeyi (sema varsayilanlari +
    veri seti formati) uygular; bu yardimci ikisini tek cagriya toplar.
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
    """Sablon LoRA adaptoru degil TUM agirliklari mi egitiyor."""
    return not isinstance(config, LoraConfig) and not hasattr(config, "lora_r")


async def _node_capacity_mb(node: Any | None) -> tuple[int, str]:
    """On-ucusun karsilastirdigi bellek kapasitesi ve kaynagi (M6).

    TEK kaynak `services/hardware.usable_memory_mb`: Donanim sayfasi ayni
    orani kullanir. Isi alacak dugumun olculen bellegi biliniyorsa o;
    bilinmiyorsa etkin donanim profili (secim -> olcum -> acikca isaretli
    yedek). Eskiden yedek `settings.gpu_vram_total_mb` (8188) idi ve
    kapasite sayfasiyla celisebiliyordu (BUG-DEPLOY-6).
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
    """On kontrolun kapasitesi, oturumlarin tuttugu bellek ve kart.

    Doner: (kullanilabilir bellek, kaynak, oturumlarin tuttugu MB, oturum sayisi,
    kart). Tek kartta dugumun bellegi (eskisi gibi). Birden fazla kartta istenen
    kartin; Otomatik iste oturumlar dusuldukten sonra en cok yeri kalan kartin
    bellegi: kosucu da isi oraya yerlestirir (services/gpu_devices).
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
        raise NotFoundError("Veri seti versiyonu bulunamadi.")
    dataset = (
        await session.execute(select(Dataset).where(Dataset.id == version.dataset_id))
    ).scalar_one()
    return version, dataset


async def _load_base_model(session: AsyncSession, base_model_id: uuid.UUID) -> BaseModelCatalog:
    model = (
        await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.id == base_model_id))
    ).scalar_one_or_none()
    if model is None:
        raise NotFoundError("Taban model bulunamadi.")
    return model


# bitsandbytes CUDA cekirdeklerine baglidir. Bu secenekler onsuz
# calismaz; `paged_*` ve `*_8bit` optimizer'lari da ayni pakete baglidir.
# Tek kaynak `app.services.nodes`: ayni kontrol kapasite hesabi, egitim
# on-ucusu ve degerlendirmede kullanilir. Eski adlar korunuyor ki bu
# modulu iceriden kullanan cagrilar degismesin.
BITSANDBYTES_QUANTIZATIONS = nodes.BITSANDBYTES_QUANTIZATIONS
_needs_bitsandbytes = nodes.needs_bitsandbytes
_current_node = nodes.current_node


def _quantization_allowed(quantization: str, supported: list[str]) -> bool:
    """Secilen quantization bu taban modelde kullanilabilir mi?

    Katalogda IKI kelime dagarcigi karisik duruyor. Sablon enum'lari
    "quantization yok" icin `none` der; egitim quantization katalogu ayni
    seyi dtype'iyle birlikte soyler: `none-bf16`, `none-fp16`, `none-fp32`.
    18 taban modelin 11'i `none`, 4'u `none-bf16/fp16` tasiyor.

    Ikisi ayni seyi anlattigi icin karsilastirmada denk sayilirlar. Veriyi
    tek dagarciga cevirmek daha temiz olurdu ama mevcut kayitlari
    migration'la degistirmek gerekirdi; esdeglik burada kurulur ve
    `test_base_model_quantizations_are_known` her iki dagarcigin da
    disina cikilmasini engeller.
    """
    return training_defaults.quantization_allowed(quantization, supported)


# Kayit defterinde olan ama EGITIM isi olarak kuyruga alinamayan sablonlar.
# `evaluation-only` degerlendirme hattinin kosturucusudur; egitim isi olarak
# gonderildiginde `evaluate.py` `eval_run_id` arayip her seferinde KeyError
# ile dusuyordu (BUG-23).
NON_TRAINING_TEMPLATES: dict[str, str] = {
    "evaluation-only": (
        "'evaluation-only' bir egitim sablonu degildir; degerlendirme "
        "Degerlendirmeler sayfasindan (POST /evaluations) baslatilir."
    ),
}


async def _quota_issue(session: AsyncSession, project_id: uuid.UUID) -> PreflightIssue | None:
    """Kota asildiysa on-ucus hatasi; kural `quotas.assert_within`te tek yerde."""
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
    "Erken durdurma bir dogrulama bolumu gerektirir; bu veri seti "
    "versiyonunda validation bolumu bos. Split oranlarini duzeltin ya da "
    "`early_stopping_patience` degerini 0 yapin."
)


def early_stopping_issue(
    resolved: dict[str, Any], version: DatasetVersion
) -> PreflightIssue | None:
    """Erken durdurma istenmis ama dogrulama bolumu yok (BUG-9).

    Bu kontrol yalnizca is olustururken vardi: on-ucus "Baslat"i yesil
    gosteriyor, tiklayinca 422 geliyordu. Iki yol ayni kurali kullanir.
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
    """Isin host RAM ihtiyaci is konteynerinin sinirina sigiyor mu.

    Unsloth checkpointing'i katman sinirlarini host RAM'e tasir: uzun baglamda
    sinir GPU degil host RAM'dir (Arch, 15 GB RAM, 8 GB kart: Qwen3-1.7B 16K
    tokende GPU'nun yarisini kullanirken 24K'da konteyner OOMKilled oldu).
    Hugging Face yolunda ihtiyac baglamdan bagimsizdir (`HF_LLM_HOST_BASE_MB`);
    masaustunde otomatik sinir onun altina dusebilir (2026-10-13: is 4,5
    dakika sonra OOMKilled oldu). O yolda duzeltme onerisi yoktur.
    Sinir ayardan gelir (`local_docker.configured_job_memory_limit_mb`):
    sabit sinir asiliyorsa is kesin durdurulur (hata); otomatik sinir is
    baslarken gorulen bos bellege baglidir (uyari). Birlesik bellekte bu pay
    GPU tahminine eklenir; ayrica denetlenmez.
    """
    if estimate.host_ram_mb is None:
        return None
    from app.compute import local_docker

    try:
        available: int | None = await asyncio.to_thread(local_docker.available_memory_mb)
    except Exception:  # psutil okunamadi: olcum yok, uyari yok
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
        # Formul olcumle yukseltildiyse (kalibrasyon) butce ayni oranla kuculur;
        # aksi halde onerilen uzunluk yine sigmaz.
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
            f"Unsloth bu ayarda ~{needed} MB host RAM kullanir (katman sinirlari "
            f"host'a tasinir); is konteynerinin siniri {budget} MB. Is host RAM'i "
            "yetmedigi icin durdurulur."
            if unsloth
            else f"Egitim ~{needed} MB host RAM kullanir; is konteynerinin siniri "
            f"{budget} MB. Is host RAM'i yetmedigi icin durdurulur."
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
        f"Unsloth bu ayarda ~{needed} MB host RAM kullanir (katman sinirlari "
        f"host'a tasinir); su an ise verilebilecek bos bellek {budget} MB. Bellek "
        "bosalmazsa is host RAM'i yetmedigi icin durdurulur."
        if unsloth
        else f"Egitim ~{needed} MB host RAM kullanir; su an ise verilebilecek bos "
        f"bellek {budget} MB. Diger uygulamalari kapatip bellek bosaltin; aksi "
        "halde is host RAM'i yetmedigi icin durdurulur."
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
    """Dizi uzunlugu modelin destekledigi baglami asiyor mu (uyari).

    Konum kodlamasi egitimde gorulmemis uzunluklara genellenmez; sema siniri
    32K'ya cikinca kucuk baglamli bir modelde bu ayar sessizce kalite kaybi
    olurdu.
    """
    if shape.context_length <= 0 or seq_len <= shape.context_length:
        return None
    return PreflightIssue(
        code="seq_exceeds_model_context",
        severity="warning",
        message=(
            f"max_seq_length {seq_len}; model en fazla {shape.context_length} token "
            "baglamla egitildi. Daha uzun dizilerde konum kodlamasi bozulabilir."
        ),
        field="max_seq_length",
        detail={"max_seq_length": seq_len, "context_length": shape.context_length},
        fix=(
            {"max_seq_length": shape.context_length} if "max_seq_length" in config_fields else None
        ),
    )


# RoBERTa ailesinde konum tablosu dolgu ofsetiyle baslar: 514 konumun 512'si
# dizi icindir (`padding_idx + 1`).
_POSITION_OFFSET_FAMILIES = frozenset({"roberta", "xlm-roberta", "camembert"})


def encoder_positions_issue(
    base_model: BaseModelCatalog, *, seq_len: int, config_fields: set[str]
) -> PreflightIssue | None:
    """Kodlayicida dizi uzunlugu modelin konum tablosunu asiyor mu (HATA).

    Causal LM'de bu bir uyaridir (konum kodlamasi uzun diziye genellenmeyebilir).
    Mutlak konum tablolu kodlayicida (BERT, RoBERTa) tablo disindaki konum
    egitimi indeks hatasiyla cokertir; sema siniri 8.192'ye cikinca (GitHub #3)
    512 konumlu bir modelde bu ancak konteynerde gorulurdu.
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
            f"max_seq_length {seq_len}; bu kodlayici model en fazla {positions} konum "
            "tasiyor. Daha uzun dizide egitim indeks hatasiyla durur."
        ),
        field="max_seq_length",
        detail={"max_seq_length": seq_len, "context_length": positions},
        fix={"max_seq_length": positions} if "max_seq_length" in config_fields else None,
    )


# Metin ureten (causal LM) sablonlarin bekledigi katalog gorevleri.
_CAUSAL_TASKS = frozenset({"llm-sft", "llm-preference", "llm-pretrain"})


def model_template_issues(spec: Any, base_model: BaseModelCatalog) -> list[PreflightIssue]:
    """Taban model bu sablonla egitilebilir mi (BUG-3).

    Katalogda her modelin modalitesi ve gorev turleri yazili; on-ucus bunlara
    bakmiyordu. Bir encoder (MiniLM) `llm-sft-lora` icin kuyruga aliniyor,
    model yuklenirken ya da ilk adimda dusuyordu.

    Kesin uyumsuzluk HATA'dir (modalite farkli; metin ureten sablona metin
    uretmeyen model). Katalogda o gorev icin isaretlenmemis ama mimari
    olarak calisabilecek model yalnizca UYARI alir: katalog eksik olabilir.
    """
    issues: list[PreflightIssue] = []
    if base_model.weights_format == "gguf":
        # GGUF nicemlenmis bir cikarim bicimidir (llama.cpp gradyan hesaplamaz,
        # ADR-0009); yerel GGUF katalogda yalnizca oturum icin durur (GitHub #4).
        return [
            PreflightIssue(
                code="gguf_not_trainable",
                severity="error",
                message=(
                    f"'{base_model.display_name}' bir GGUF modeli: nicemlenmis agirlik "
                    "egitilemez. Ayni modelin Hugging Face klasorunu (safetensors) "
                    "kataloga ekleyin; GGUF'u cikarim oturumunda kullanin."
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
                    f"'{base_model.display_name}' bir '{model_modality}' modeli; "
                    f"'{spec.key}' sablonu '{spec.modality}' modeli bekliyor."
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
                    f"'{spec.key}' metin ureten (causal LM) bir taban model ister; "
                    f"'{base_model.display_name}' bu gorevler icin kataloglanmis: "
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
                    f"'{base_model.display_name}' katalogda '{spec.task_type}' gorevi icin "
                    "isaretlenmemis; mimari uygunsa calisir ama dogrulanmadi."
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
    """ALLOW_TRAINING_EGRESS=false iken is kosabilir mi (compute/egress.py).

    local-docker: model paylasilan HF onbelleginde yoksa is indirme adiminda
    duser; bu is kuyruga girmeden soylenir. local-process: ag duzeyinde
    yalitim yapilamaz; bu acikca uyari olarak yazilir.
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
    """Sablondan kalkan alanlar istekte varsa ne degistigini soyler.

    Eski islerin config'leri ve kopyalari bu alanlari tasir; sablon onlari
    okurken atar. Sessizce atmak, kullanicinin sectigini sandigi davranisi
    gizlerdi: eski varsayilan referanssiz DPO'ydu, artik referansla kosar.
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
        message="Bu alanlar TRL 1.x ile kalkti ve yok sayildi. "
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
    """Coklu yuvada: is bellek butcesine hic sigmiyor mu, su an sigiyor mu.

    Kosucu ayni karari baslarken verir (services/admission); on kontrol onu
    onceden soyler. Tek yuvada (defter kapali) sessizdir. Birden fazla kartta
    istenen kartin (Otomatik: en cok bos yeri olan kartin) butcesi.
    """
    from app.services import admission

    if not admission.enabled() or not estimate_mb:
        return None
    budget = await admission.snapshot(session, device_index=device_index)
    # Ayrik GPU'da butce kartin kullanilabilir kismidir; ona sigmayan tahmini
    # VRAM denetimi zaten hata olarak soyler.
    if float(estimate_mb) > budget.budget_mb:
        if not budget.unified_memory:
            return None
        return PreflightIssue(
            code="memory_budget_too_small",
            severity="error",
            message=(
                f"Tahmini bellek {float(estimate_mb):.0f} MB; makinenin is butcesi "
                f"{budget.budget_mb} MB (isletim sistemi ve platform payi dusulmus). Daha kucuk "
                "bir model, nicemleme ya da dizi uzunlugu secin."
            ),
            detail={"estimate_mb": round(float(estimate_mb)), "budget_mb": budget.budget_mb},
        )
    need = min(admission.reservation_mb(estimate_mb), budget.budget_mb)
    if need > budget.free_mb:
        return PreflightIssue(
            code="memory_wait",
            severity="info",
            message=(
                f"Bu is ~{need} MB ayiracak; su an butcede {max(0, budget.free_mb)} MB bos "
                f"(kosan isler {budget.held_mb} MB, oturumlar {budget.sessions_mb} MB). "
                "Kuyrukta bekler, yer acilinca kendiliginden baslar."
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
    """Egitim oncesi tum kontroller (Bolum 8.1).

    Kapasiteyi asan konfigurasyon kuyruga ALINMAZ; somut oneri uretilir.
    """

    issues: list[PreflightIssue] = []
    spec = get_template(payload.template_key)
    # Isi alacak dugum. Duzeltme yamalari ve sure tahmini buna gore kurulur;
    # bilinmiyorsa hicbir sey tahminle engellenmez.
    node = await _current_node(session)
    if payload.device_index is not None:
        # Birden fazla GPU'lu makinede secilen kart bu makinede olmali.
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
    # Gonderilmeyen alanlar `/templates`'in gosterdigi dugum varsayilaniyla.
    config = spec.parse_config(training_defaults.fill_hardware_defaults(spec, payload.config, node))
    resolved = config.model_dump()
    config_fields = set(spec.config_model.model_fields)
    # `auto` quantization (LLM sablonlari): aday bf16 LoRA; taban model ve
    # bellek tahmini bilinince kesinlesir. Arka uc karari, dogrulama ve is
    # kaydi somut degeri gorur; `auto` hicbir yere yazilmaz.
    auto_quantization = resolved.get("quantization") == training_defaults.AUTO_QUANTIZATION
    auto_reason: str | None = None
    if auto_quantization:
        resolved["quantization"] = training_defaults.UNQUANTIZED
    # Onceki versiyondan baslayan iste adaptor ayarlari kaynaktan gelir; VRAM
    # tahmini ve is kaydi gercekte kosacak degerleri gorur.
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
    # Egitim arka ucu (Hugging Face / Unsloth). Taban model bilinince
    # mimarisine gore yeniden karar verilir; is kaydina bu karar yazilir.
    backend_decision = training_backend.decide(
        template_key=spec.key, config=resolved, node=node, family=None
    )

    # --- Sablon bir egitim sablonu mu ---------------------------------------
    if spec.key in NON_TRAINING_TEMPLATES:
        issues.append(
            PreflightIssue(
                code="template_not_trainable",
                severity="error",
                message=NON_TRAINING_TEMPLATES[spec.key],
                detail={"template_key": spec.key},
            )
        )

    # --- Kota --------------------------------------------------------------
    # Kota eskiden yalnizca is OLUSTURULURKEN denetleniyordu: on-ucus
    # "kuyruga alinabilir" deyip ardindan POST 409 `quota_exceeded` donuyordu
    # (BUG-11). Tek kaynak `quotas.assert_within`; burada hata olarak gosterilir.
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
                        f"Veri seti versiyonu '{version.status}' durumunda. "
                        "Once dogrulamanin tamamlanmasi gerekir."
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
                        f"'{spec.key}' sablonu '{dataset.dataset_format}' formatini "
                        f"kabul etmiyor. Kabul edilenler: "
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
        # Sablon formati config'te de tasiyorsa (SFT: instruction/messages/
        # sharegpt) ikisi ayni olmali. Egitim betigi satirlari config'teki
        # formata gore okur; "messages" veri setiyle varsayilan
        # "instruction" kalirsa her satir yanlis ayristirilirdi.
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
                        f"Veri seti '{dataset.dataset_format}' formatinda, konfigurasyon "
                        f"'{configured_format}' diyor. Egitim satirlari yanlis okur."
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
                        f"Veri seti modalitesi '{dataset.modality}', sablon "
                        f"'{spec.modality}' bekliyor."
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
            # Egitim betigi tek etiketli yolda listeyi sozluk anahtari yapar
            # ve KeyError ile coker; kuyruga almadan once soylenir.
            issues.append(
                PreflightIssue(
                    code="multi_label_data",
                    severity="error",
                    message=(
                        f"Veri seti cok etiketli: {multi_rows} satirda etiket bir liste. "
                        "Tek etiketli egitim (problem_type = single_label) bu satirlari "
                        "okuyamaz; 'multi_label' secin."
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
                        f"{leakage['pair_count']} train/eval yakin kopya var; "
                        "degerlendirme sonuclari iyimser cikabilir."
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
                message="Bu sablon icin bir veri seti versiyonu secmelisiniz.",
                field="dataset_version_id",
            )
        )

    # --- Taban model ve VRAM ---------------------------------------------
    vram_payload: dict[str, Any] = {}
    if spec.requires_base_model:
        if payload.base_model_id is None:
            issues.append(
                PreflightIssue(
                    code="base_model_required",
                    severity="error",
                    message="Bu sablon icin bir taban model secmelisiniz.",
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
            # Bos birakilan alanlar (lora_dropout) kosacak arka ucun degerini
            # alir; VRAM tahmini ve is kaydi somut degeri gorur.
            training_backend.fill_backend_defaults(resolved, backend_decision.backend)
            # Sablon quantization SECIMI sunmuyorsa (encoder ince ayari,
            # tablo, gorsel) dogrulanacak bir sey de yoktur. Eskiden burada
            # varsayilan olarak "none" konuluyor ve katalogu `none-bf16`
            # diyen modellerde on-ucus HATA veriyordu: ayni sablon, secilen
            # BERT'e gore calisiyor ya da calismiyordu.
            offers_choice = "quantization" in spec.config_model.model_fields
            quantization = str(resolved.get("quantization", ""))
            supported = [str(q) for q in (base_model.supported_quantizations or [])]
            if offers_choice and supported and not _quantization_allowed(quantization, supported):
                issues.append(
                    PreflightIssue(
                        code="quantization_unsupported",
                        severity="error",
                        message=(
                            f"'{base_model.display_name}' icin '{quantization}' "
                            f"desteklenmiyor. Desteklenen: {', '.join(supported)}"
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
                            f"'{base_model.display_name}' kapali bir HF deposu. "
                            "Hugging Face token'i tanimli degil; Ayarlar > Kimlik "
                            "bilgileri bolumunden girin."
                        ),
                        field="base_model_id",
                        detail={"model_name": base_model.display_name},
                    )
                )
            elif base_model.requires_hf_token and base_model.hf_id and not base_model.local_path:
                # Token var ama bu depoya erisim izni olmayabilir (or. Meta'nin
                # onayi): is kuyruga girip indirmede dusmesin.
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
            # Dogrulama bir GPU'ya baglidir. Seed kayitlari RTX 4060 icin
            # yazilmistir; baska bir makinede "dogrulandi" demek olculmemis
            # bir guven satmak olur, bu yuzden hangi GPU oldugu soylenir.
            current_gpu = node.gpu_model if node else None

            # bitsandbytes CUDA'ya baglidir. Kapasite hesaplayicisi bunu
            # zaten soyluyordu ama EGITIM on-ucusu bakmiyordu: Apple
            # Silicon'da varsayilan konfigurasyon (4bit-nf4 +
            # paged_adamw_8bit) kuyruga aliniyor, model yuklenirken
            # `PackageNotFoundError` ile dusuyordu. Engel burada kurulur.
            bnb_fields = _needs_bitsandbytes(resolved)
            if bnb_fields and node is not None and node.backend not in {"cuda", "rocm"}:
                bnb_fix = training_defaults.bitsandbytes_fix(bnb_fields, supported)
                issues.append(
                    PreflightIssue(
                        code="bitsandbytes_unavailable",
                        severity="error",
                        message=(
                            f"bitsandbytes CUDA cekirdeklerine baglidir; bu makinede "
                            f"'{node.backend}' arka ucu var. "
                            + (
                                "quantization='none' ve optim='adamw_torch' secin (bf16 LoRA)."
                                if bnb_fix is not None
                                else "Bu model yalnizca 4-bit/8-bit ile kataloglanmis; "
                                "quantization'siz calisan daha kucuk bir model secin."
                            )
                        ),
                        field=bnb_fields[0],
                        # `variant`: arayuz iki cumleden hangisini kuracagini
                        # buradan okur (yama var / model yalnizca 4-8 bit).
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
                        message="Bu model hicbir GPU'da dogrulanmadi; tahmin daha belirsiz.",
                        field="base_model_id",
                    )
                )
            elif current_gpu and verified_on and verified_on != current_gpu:
                issues.append(
                    PreflightIssue(
                        code="model_verified_on_other_gpu",
                        severity="warning",
                        message=(
                            f"Bu modelin dogrulamasi {verified_on} icin yapildi; "
                            f"bu makinede {current_gpu} var. Tahmin daha belirsiz."
                        ),
                        field="base_model_id",
                        detail={"verified_on": verified_on, "current": current_gpu},
                    )
                )

            # Tam ince ayarda (LoRA'siz encoder sablonlari) HER parametrenin
            # gradyani ve optimizer durumu vardir. Eskiden `full_finetune`
            # gecilmiyordu; LoRA formulu q/v icin minik bir sayi uretiyordu
            # (MiniLM: gradyan 0.3 MB, gercekte ~90 MB) ve 800 MB sabit ek
            # yuk hatayi kucuk modelde gizliyordu (BUG-2). Bu sablonlarda
            # optimizer secimi yoktur: Trainer varsayilani AdamW (fp32 durum).
            full_finetune = _is_full_finetune(config)
            # Acik cikarim oturumlarinin tuttugu bellek egitime kalmaz. Birden
            # fazla kartta kapasite isin kartinin (Otomatik: en uygun kartin).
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
                            f"{reserving_sessions} acik cikarim oturumu ~{reserved_mb} MB bellek "
                            f"tutuyor; tahmin kalan {capacity_mb} MB ile karsilastirildi."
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
                # Sozcuk dagarcigi boyutunda logit yalnizca metin/konusma
                # URETEN modellerde vardir; encoder'in basligi sinif sayisi
                # kadardir.
                "vocab_logits": spec.produces_causal_lm or spec.task_type == TaskType.ASR,
                # Olculen tepe degerler arka uca gore ayrilir: Unsloth olcumu
                # Hugging Face tahminini (ve tersi) kalibre etmez.
                "backend": backend_decision.backend,
                # CUDA disinda egitim fp32'dir (training/common/device.py).
                "device": str(getattr(node, "backend", "") or "cuda"),
                # Goruntu ve seste `max_seq_length` yoktur: konumlar yamadan,
                # ses suresinden ve etiket uzunlugundan gelir.
                "activation": activation_shape(
                    str(spec.task_type),
                    resolved,
                    seq_len=int(resolved.get("max_seq_length", 512)),
                    causal_lm=spec.produces_causal_lm,
                ),
                # Birlesik bellekte Unsloth'un host'a tasidigi pay ayni havuzdadir.
                "unified_memory": unified_memory,
                # SFT ve CPT'de HF yolu parcali kayip kullanir: logit tensoru tek
                # parca kadardir (lm_head adaptorle egitilmiyorsa).
                "chunked_logits": spec.key in CHUNKED_LOSS_TEMPLATES
                and backend_decision.backend == "hf"
                and not _adapts_lm_head(config),
                # HF yolunda dil modeli LoRA'sinin host RAM'i de tahmin edilir:
                # otomatik is siniri masaustunde ihtiyacin altina dusebilir.
                "hf_host_ram": spec.produces_causal_lm
                and backend_decision.backend == "hf"
                and not full_finetune,
                # Unsloth'ta dropout birlesik LoRA cekirdeklerini kapatir.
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
            # Oneri motoru donanimi ve sablonu bilmez; burada uygulanabilir
            # olanlar ayiklanir (MPS'te "4-bit'e gecin" onerilmez).
            estimate.suggestions = training_defaults.usable_suggestions(
                estimate.suggestions,
                config_fields=config_fields,
                node=node,
                supported_quantizations=supported,
            )
            # Her oneri kendi config yamasini tasir (`fix`): gostergedeki
            # "Uygula" batch'i 1 yaparken birikimi de ayni oranda artirir.
            # Eskiden yalnizca `field`/`value` uygulaniyordu; efektif batch
            # sessizce kuculuyordu.
            for suggestion in estimate.suggestions:
                patch = training_defaults.suggestion_fix([suggestion], resolved, config_fields)
                if patch is not None:
                    suggestion["fix"] = patch
            vram_payload = estimate.to_dict()
            vram_payload["capacity_source"] = capacity_source
            # Birden fazla kartta kapasitenin hangi karttan geldigi.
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
                            f"Tahmini VRAM {estimate.total_mb:.0f} MB, kapasite "
                            f"{estimate.capacity_mb} MB. Bu konfigurasyon kuyruga alinamaz."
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
                            f"Tahmini VRAM kapasitenin %{estimate.utilization * 100:.0f}'i. "
                            "Sinirda; OOM riski var ama devam edebilirsiniz."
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
                            f"Tahmin, belirlediginiz max_vram_mb ({soft_limit} MB) "
                            "degerinin uzerinde."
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

    # --- Onceki versiyonun agirliklarindan baslama -----------------------
    # Is olusturulurken ayni kontrol ozgul hata kodlariyla yapilir; on-ucus
    # ayni sonucu tiklamadan ONCE gosterir (BUG-10: alan eskiden hic
    # okunmuyordu).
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
                            "Onceki versiyonun adaptoru kendi ayarlariyla yuklenir; su "
                            f"alanlar kaynaktan alindi: {summary}."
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

    # --- Modalite kapisi ---------------------------------------------------
    if spec.modality not in ENABLED_MODALITIES:
        issues.append(
            PreflightIssue(
                code="modality_disabled",
                severity="error",
                message=f"'{spec.modality}' modalitesi bu surumde kapali.",
                detail={"modality": str(spec.modality)},
            )
        )

    # --- Disk esigi --------------------------------------------------------
    disk = await disk_status(session)
    if disk.over_threshold:
        issues.append(
            PreflightIssue(
                code="disk_threshold_exceeded",
                severity="error",
                message=(
                    f"Disk kullanimi %{disk.used_percent:.1f} ve esik "
                    f"%{disk.threshold_percent}. Yeni job kuyruga alinmiyor. "
                    "Eski checkpoint'leri temizleyin."
                ),
                detail={
                    "used_percent": round(float(disk.used_percent), 1),
                    "threshold_percent": disk.threshold_percent,
                },
            )
        )

    # --- Kuyruk durumu -----------------------------------------------------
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
                    f"Kuyrukta {active} job var. GPU eszamanliligi 1; bu job sira bekleyecek."
                    if concurrency == 1
                    else f"Kuyrukta {active} job var. GPU eszamanliligi {concurrency}; bu job "
                    "bellek butcesine sigarsa yanlarinda kosar, sigmazsa bir is bitince baslar."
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

    # Taban model secilmemisse arka uc karari ilk karardir.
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
                "Bu sablon icin tokenizasyon ve label-mask onizlemesi onaylanmadan "
                "job kuyruga alinamaz."
            ),
            code="tokenization_preview_required",
        )

    # Kota IS OLUSTURULURKEN: kuyruga girmis bir isi yarida kesmek
    # harcanan GPU saatini bosa atardi.
    from app.services import quotas

    await quotas.assert_within(session, payload.project_id)

    # Erken durdurma bir dogrulama bolumu ister. Bunu konteynere
    # birakmak, kullaniciyi kuyruga girip dusen bir isle bekletirdi:
    # bolum sayilari zaten veri seti versiyonunda yazili. On-ucus da ayni
    # kurali `early_stopping_issue` ile gosterir; burada ozgul kodla (422)
    # reddedilir ki istemci nedeni genel `preflight_failed`ten ayirabilsin.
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

    # Onceki bir versiyonun agirliklarindan baslamak (SFT -> DPO).
    # Devam etmekle AYNI ANDA istenemez: biri egitim durumunu geri
    # yukler, digeri sifirdan baslar. Ikisini birden kabul etmek,
    # hangisinin kazandigini konteynere birakmak olurdu. On-ucustan ONCE
    # denetlenir ki istemci genel `preflight_failed` yerine ozgul kodu alsin.
    if payload.init_from_model_version_id is not None:
        if payload.resume_from_checkpoint_id is not None:
            raise ValidationError(
                "Ayni is hem checkpoint'ten devam edip hem baska bir "
                "versiyonun agirliklarindan baslayamaz; birini secin.",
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
            # Adaptor ayarlari kaynak versiyondan alinir; is kaydi ve VRAM
            # tahmini gercekte kosacak degerleri gorur (on-ucusla ayni).
            init_from_model_version_id=payload.init_from_model_version_id,
        ),
    )
    if not result.can_queue:
        errors = [i for i in result.issues if i.severity == "error"]
        if any(i.code == "disk_threshold_exceeded" for i in errors):
            from app.services import webhooks

            # Isi reddeden surec diski DOGRU yerden olcer (verinin yasadigi
            # disk). Host'ta calisan bir worker'in GC olcumu baska bir diske
            # bakabilir; alarm yalnizca ona bagli olsaydi hic calmazdi.
            await webhooks.notify_disk_state(result.disk or {})
            raise ResourceExhaustedError(
                errors[0].message,
                code="disk_threshold_exceeded",
                detail={"disk": result.disk},
            )
        raise PreconditionError(
            "Konfigurasyon on-ucus kontrolunden gecmedi; job kuyruga alinmadi.",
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

    # Tokenizasyon onizlemesi SUNUCUDA dogrulanir (BUG-5): parmak izi, bu
    # veri seti + taban model + render ayarlari icin sunucunun urettigi
    # onizlemeden gelmelidir. Eskiden herhangi bir dize ("bogus") kabul
    # ediliyordu; "zorunlu onizleme" yalnizca istemci tarafindaydi.
    if spec.requires_tokenization_preview:
        from app.services.tokenization import assert_preview_fingerprint

        assert_preview_fingerprint(
            str(payload.tokenization_preview_fingerprint),
            template_key=spec.key,
            dataset_version_id=payload.dataset_version_id,
            base_model_id=payload.base_model_id,
            config=result.resolved_config,
        )

    # Devam edilecek checkpoint TIKLAMA ANINDA dogrulanir. Bu koruma
    # "Devam ettir" yolunda vardi, burada yoktu: yabanci bir sablonun
    # checkpoint'i 201 ile kabul ediliyordu.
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
        # On-ucusun karari; kosucu imaji buradan secer (Unsloth ya da HF).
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
        raise NotFoundError("Egitim job'i bulunamadi.")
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
    """Kuyruktaki sira: arq'in kullandigi puanla ayni kural (queue.priority_time).

    Puan `kuyruga girme - (1000 - oncelik) saat`; kucuk puan once calisir.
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
            f"Job zaten '{job.status}' durumunda; iptal edilemez.", code="job_terminal"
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
    # Henuz baslamamis job'i ve kosucusu kalmamis (baglantisi kopmus) job'i
    # dogrudan iptal et. Eskiden kopmus is ne iptal ediliyor (durum degismiyordu)
    # ne de siliniyordu ("once iptal edin"): "Baglantisi kopan isler" listesinde
    # sonsuza dek kaliyordu. Is hala bir yerde yasiyorsa kosucusu iptal istegini
    # gorur ve konteyneri durdurur.
    if job.status in {str(JobStatus.QUEUED), str(JobStatus.ORPHANED)}:
        orphaned = job.status == str(JobStatus.ORPHANED)
        job.status = str(job_state.assert_transition(job.status, JobStatus.CANCELLED))
        job.error_code = str(JobErrorCode.CANCELLED)
        job.error_message = (
            "Worker baglantisi koptuktan sonra iptal edildi."
            if orphaned
            else "Kuyruktayken iptal edildi."
        )
        job.finished_at = utcnow()
        await session.flush()
        if job.sweep_id is not None:
            from app.services import sweeps as sweep_service

            await sweep_service.refresh_status(session, job.sweep_id)
    await session.flush()
    return job


def _common_issues(issue_lists: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Her denemede ortak olan on-ucus sorunlari (koda gore), ilk gorulen haliyle."""
    if not issue_lists or any(not issues for issues in issue_lists):
        return []
    shared = set.intersection(*({issue["code"] for issue in issues} for issues in issue_lists))
    return [issue for issue in issue_lists[0] if issue["code"] in shared]


async def plan_sweep(session: AsyncSession, payload: Any) -> dict[str, Any]:
    """Taramayi OLUSTURMADAN her denemenin on-ucus sonucunu dondurur.

    Kullanici "Tarama baslat"a basmadan once hangi kombinasyonun kuyruga
    girecegini, hangisinin neden reddedilecegini ve tahmini VRAM/sureyi
    gorur. Kurallar `create_job`in on-ucusuyla AYNIDIR (ayni `preflight`
    cagrisi); hicbir kayit yazilmaz.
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
            # Alanlar arasi kural (or. lora_alpha / lora_r) tek tek degerde
            # degil, kombinasyonda bozulur.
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
        # Sure yalnizca OLCULMUS denemelerden toplanir; olculmeyen varsa
        # toplam eksik sayilir, uydurulmaz.
        "estimated_seconds": sum(durations) if durations else None,
        "estimated_trials": len(durations),
    }


async def create_sweep(
    session: AsyncSession,
    payload: Any,
    *,
    user_id: uuid.UUID,
) -> tuple[Any, list[Any]]:
    """Arama uzayini denemelere acar ve her birini NORMAL is olarak kurar.

    Her deneme `create_job`tan gecer: on-ucus, VRAM kapisi, disk esigi,
    tokenizasyon onizlemesi. On-ucusun reddettigi kombinasyon sessizce
    atilmaz; gerekcesiyle birlikte taramaya yazilir. Boylece "8 deneme
    istedim, 5'i kosuyor" durumu aciklanabilir kalir.
    """
    from app.models.sweep import HyperparameterSweep
    from app.schemas.training import JobCreate
    from app.services import sweeps as sweep_service

    # Alan adlari, degerler ve sabit ayarlar ONCE dogrulanir: sorun degerin
    # kendisindeyse tarama hic olusturulmaz ve hangi alan oldugu soylenir.
    combinations = sweep_service.prepare(
        payload.template_key,
        payload.search_space,
        payload.base_config,
        strategy=payload.strategy,
        max_trials=payload.max_trials,
        seed=payload.seed,
    )
    metric_key = sweep_service.normalize_metric_key(payload.template_key, payload.metric_key)

    # TARAMA CAPINDAKI kosullar denemeye gore degismez; her denemeyi tek
    # tek "reddedildi" diye yazmak yerine tarama hic olusturulmaz (409).
    # Canli yasandi (BUG-12): kota 0 iken tarama 201 + `failed` ile
    # olusuyor, her deneme `quota_exceeded` ile "reddediliyordu".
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
            "Bu sablon icin tokenizasyon onizlemesi onaylanmadan tarama baslatilamaz.",
            code="tokenization_preview_required",
        )
    disk = await disk_status(session)
    if disk.over_threshold:
        raise ResourceExhaustedError(
            (
                f"Disk kullanimi %{disk.used_percent:.1f} ve esik "
                f"%{disk.threshold_percent}. Tarama kuyruga alinmadi."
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
            # Her deneme kendi SAVEPOINT'inde kurulur: reddedilen bir
            # denemenin yarim kalan yazimlari (or. model kaydi) oturumu
            # kirletmez.
            async with session.begin_nested():
                job = await create_job(session, create, user_id=user_id)
        except (ValidationError, ConflictError, PreconditionError) as error:
            # Denemeye OZGU red (VRAM'i asan kombinasyon, gecersiz deger,
            # erken durdurma kosulu...). Eskiden `PreconditionError`
            # (on-ucus reddi) burada yakalanmiyordu: tek bir kombinasyonun
            # VRAM'i asmasi TUM taramayi 409 ile dusuruyor, gecerli
            # denemeler de kosmuyordu (BUG-19).
            detail = dict(getattr(error, "detail", None) or {})
            rejected.append(
                {
                    "overrides": overrides,
                    "code": getattr(error, "code", None),
                    "reason": str(error),
                    "issues": list(detail.pop("issues", None) or []),
                    # Kodun metnindeki sayilar (or. sablon adi) arayuzde
                    # cevrilerek kurulur.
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
        # Hicbir deneme kuyruga giremiyorsa tarama OLUSTURULMAZ: 201 +
        # `failed` donmek, kullaniciya "tarama basladi" dedirtip bitmeyecek
        # bir kayit birakmakti. Her denemenin reddedilme nedeni yanitta.
        raise PreconditionError(
            "Taramanin hicbir denemesi kuyruga alinamadi; tarama olusturulmadi.",
            code="sweep_no_viable_trials",
            detail={
                "rejected": rejected,
                "requested": len(combinations),
                # Butun denemeleri dusuren ORTAK neden (or. veri seti secilmedi):
                # denemeye degil taramanin kendisine aittir, bir kez soylenir.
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
    """Taramayi siler; KOSMUS deneme verisi kaybolmaz.

    - Bekleyen ya da kosan denemesi olan tarama silinmez: once durdurulur.
      Aksi halde kuyruktaki is sahibi olmayan bir deneme olarak kosardi.
    - Hic kosmamis denemeler (kuyruktayken iptal, on-ucusta dusen) yalnizca
      liste kalabaligidir; taramayla birlikte silinir.
    - Kosmus denemelerin checkpoint'leri, metrikleri, model versiyonlari ve
      degerlendirmeleri vardir. Silinmezler: taramadan ayrilir ve Egitimler
      sayfasinda siradan egitim olarak kalir; yonetimleri (checkpoint silme,
      saklama politikasi) oradan yapilir.
    - Tarama icin acilan ve hic versiyonu olmayan model kaydi da silinir;
      taramadan ONCE var olan model (ayni ad yeniden kullanildiysa) korunur.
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
            "Taramanin bekleyen ya da kosan denemeleri var; once taramayi durdurun.",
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

    # Toplu silme: olaylar ve kaynak ayirmalari veritabaninda cascade ile gider.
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
    """Olculmus sure tahmini is suresi sinirini asiyorsa uyari.

    Canli (2026-10-21): ~34 saatlik egitim 24 saatlik sinirla kuyruga girdi,
    on-ucus hicbir sey soylemedi. Olcum yoksa (bu model bu donanimda ilk kez)
    sayi uydurulmaz; kosu sirasindaki izleyici ilk dakikalarda uyarir
    (`runner._watch_deadline`).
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
    head = f"Tahmini sure (~{estimate // 3600} sa) is suresi sinirini ({hours} sa) asiyor."
    tail = {
        "auto": (
            f" Egitim sinirda durur ve son checkpoint'inden kendiliginden devam eder "
            f"({resumes_needed} kez)."
        ),
        "auto_short": (
            f" {resumes_needed} devam gerekir, otomatik devam siniri {auto}: kalani elle "
            "devam ettirin ya da max_steps'i azaltin."
        ),
        "manual": " Otomatik devam kapali: sinirda durur, elle devam ettirmeniz gerekir.",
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


# Devam isinin adina eklenen ek(ler): zincirde yalnizca sonuncusu kalir.
_RESUME_SUFFIX = re.compile(r"(?: \(devam @\d+\))+$")


async def create_resume_job(
    session: AsyncSession,
    job: TrainingJob,
    *,
    checkpoint_id: uuid.UUID | None,
    user_id: uuid.UUID | None,
    name_suffix: str | None = None,
    auto: bool = False,
) -> TrainingJob:
    """Checkpoint'ten devam icin yeni bir job olusturur (Bolum 15.1).

    `user_id` None: sistemin actigi devam (sure siniri sonrasi otomatik devam,
    services/auto_resume.py); `auto` olayda isaretlenir ve zincir sayilir.
    """
    spec = get_template(job.template_key)
    if not spec.supports_resume:
        raise ConflictError(
            f"'{spec.key}' sablonu checkpoint'ten devami desteklemiyor.",
            code="resume_unsupported",
        )
    # Kaynak is hala kuyrukta/kosuyorsa devam ettirmek IKINCI bir kopya
    # yaratir: kaynak bitince iki is ayni checkpoint'ten egitir (BUG-7).
    # Once kaynagin bitmesi (ya da iptali) beklenir.
    if job_state.is_active(job.status):
        raise ConflictError(
            f"Is hala '{job.status}' durumunda; devam ettirmek icin once bitmesini "
            "bekleyin ya da iptal edin.",
            code="job_still_active",
            detail={"status": job.status},
        )

    checkpoint = await _resolve_resume_checkpoint(session, job, checkpoint_id)
    # Ayni checkpoint'ten zaten bekleyen/kosan bir devam isi varsa ikincisi
    # acilmaz: cift tiklama ya da iki sekme ayni egitimi iki kez kosturmasin.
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
            "Bu checkpoint'ten devam eden bir is zaten kuyrukta ya da kosuyor.",
            code="resume_already_active",
            detail={"job_id": str(duplicate[0])},
        )
    suffix = name_suffix or f"devam @{checkpoint.step}"
    # Zincirde ad uzamaz: "x (devam @2000) (devam @4000)" yerine "x (devam @4000)".
    # Ad alani 200 karakter; uzun bir ad + ek sigmazsa ad kirpilir, ek kalir.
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
        # Devam, checkpoint'i yazan arka ucla surer: optimizer durumu ve LoRA
        # katmanlari ayni kurulumla geri yuklenir.
        training_backend=job.training_backend,
        # Devam ayni kart isteğiyle (Otomatik ya da secilen kart).
        requested_device_index=job.requested_device_index,
        # `retry_of_job_id` BILEREK bos: o alan "OOM sonrasi otomatik
        # kucultulmus yeniden deneme" demektir. Devam isinde dolu olunca
        # liste "otomatik kucultuldu" rozeti basiyor ve devam isi OOM'a
        # duserse otomatik kucultme hic yapilmiyordu (BUG-8). Kaynak is,
        # checkpoint uzerinden (ve asagidaki olayda) izlenebilir.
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


# Onceki versiyonun adaptoru KENDI ayarlariyla yuklenir
# (training/common/peft_init.py: `PeftModel.from_pretrained`): rank, alpha,
# dropout ve hedef katmanlar kaynaktan gelir. Formdaki degerler uygulanamaz.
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
    """Model versiyonunu ureten isin konfigurasyonu (adaptor ayarlari icin); yoksa None."""
    from app.models.model import ModelVersion

    version = await session.get(ModelVersion, version_id)
    if version is None or version.source_run_id is None:
        return None
    config = (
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
    """Kaynagin adaptor ayarlarini `resolved`e yazar; acikca istenip degisenleri doner.

    Eskiden formdaki LoRA alanlari is kaydina yaziliyor ama konteynerde hic
    uygulanmiyordu: kayit ve VRAM tahmini gercekte kosandan farkliydi.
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
    """Onceki bir model versiyonundan BASLAMA istegini dogrular.

    Donus: (checkpoint, s3_prefix).

    SFT -> DPO, LLM hattinin standart adimidir; platformda iki sablon da
    vardi ama birlestirilemiyordu. Bu yol onu acar.

    Devam etmekten (resume) farki kasitli ve korunmalidir: burada
    yalnizca AGIRLIKLAR alinir. Optimizer sifirdan kurulur, adim sayaci
    0'dan baslar, sablon farkli olabilir. Kullaniciya "devam ediyorum"
    dedirtip sifirdan egitim kosturmak yanlis olurdu.

    Bugun yalnizca adaptor ureten causal LM sablonlari zincirlenebilir:
    LoRA adaptoru belirli bir mimarinin uzerine oturur. Digerleri
    SESSIZCE gecilmez, NEDENIYLE reddedilir.
    """
    from app.models.model import ModelVersion
    from app.services.evaluation import assert_weights_present
    from app.templates import get_template

    target = get_template(template_key)
    if not target.supports_init_from:
        raise ValidationError(
            f"'{template_key}' sablonu baska bir modelin agirliklarindan "
            "baslatilamaz. Bugun yalnizca adaptor ureten metin uretimi "
            "sablonlari zincirlenebilir (SFT, tercih optimizasyonu, devam "
            "egitimi).",
            code="init_from_unsupported_template",
            detail={"template_key": template_key},
        )

    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Model versiyonu bulunamadi.", code="model_version_not_found")
    if version.is_mock:
        raise ValidationError(
            "Mock (DEMO) bir versiyondan egitim baslatilamaz: o agirliklar "
            "gercek bir egitimden gelmiyor.",
            code="init_from_mock_version",
        )

    # Agirliklarin GERCEKTEN var oldugunu dogrular: checkpoint'i silinmis
    # bir versiyondan baslamak, sessizce taban modelden baslamak olurdu.
    await assert_weights_present(session, version)

    source_job = (
        await session.execute(
            select(TrainingJob)
            .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
            .where(TrainingRun.id == version.source_run_id)
        )
    ).scalar_one_or_none()
    if source_job is None:
        raise ConflictError("Versiyonu ureten kosu bulunamadi.", code="init_from_run_missing")
    if source_job.project_id != project_id:
        raise ForbiddenError(
            "Model versiyonu baska bir projeye ait.", code="init_from_other_project"
        )

    source = get_template(source_job.template_key)
    if not source.supports_init_from:
        raise ValidationError(
            f"Kaynak versiyon '{source_job.template_key}' sablonuyla uretildi "
            "ve zincirlenebilir bir adaptor tasimiyor.",
            code="init_from_incompatible_source",
            detail={"source_template": source_job.template_key},
        )
    if base_model_id is not None and source_job.base_model_id != base_model_id:
        raise ValidationError(
            "Zincirleme ayni taban model uzerinde yapilir: adaptor baska bir "
            "mimarinin uzerine yuklenemez. Yeni isin taban modelini kaynak "
            "versiyonunkiyle ayni secin.",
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
    """Devam edilecek checkpoint bu ise gercekten UYGUN mu.

    Bu kontrol "Devam ettir" yolunda (`create_resume_job`) vardi,
    kardesi olan dogrudan job olusturma yolunda YOKTU: `POST
    /training/jobs` govdesindeki `resume_from_checkpoint_id` hicbir
    dogrulamadan gecmeden kaydediliyordu.

    Canli dogrulandi: bir `text-classification` checkpoint'i
    `audio-classification` isine baslangic olarak verildi ve API
    **201** dondu. Konteyner ya cokerdi ya da - daha kotusu - yanlis
    bir baslangic noktasindan sessizce egitirdi.

    Kontrol edilenler: checkpoint var mi, silinmis mi, ayni projede mi,
    ayni sablondan mi uretildi, ayni taban modelle mi. Sonuncusu
    olmadan LoRA adaptoru baska bir mimarinin uzerine yuklenmeye
    calisilirdi.
    """
    checkpoint = (
        await session.execute(select(Checkpoint).where(Checkpoint.id == checkpoint_id))
    ).scalar_one_or_none()
    if checkpoint is None:
        raise NotFoundError("Checkpoint bulunamadi.", code="checkpoint_not_found")
    if checkpoint.deleted_at is not None:
        raise ConflictError("Bu checkpoint silinmis; devam edilemez.", code="checkpoint_deleted")

    source = (
        await session.execute(
            select(TrainingJob)
            .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
            .where(TrainingRun.id == checkpoint.run_id)
        )
    ).scalar_one_or_none()
    if source is None:
        raise ConflictError("Checkpoint'in ureten kosusu bulunamadi.", code="checkpoint_orphaned")

    if source.project_id != project_id:
        raise ForbiddenError("Checkpoint baska bir projeye ait.", code="checkpoint_other_project")
    if source.template_key != template_key:
        raise ValidationError(
            f"Checkpoint '{source.template_key}' sablonuyla uretildi; bu is "
            f"'{template_key}' sablonu. Devam etme ayni sablon icindir. "
            "Baska bir modelin agirliklarindan BASLAMAK istiyorsaniz "
            "`init_from_model_version_id` kullanin.",
            code="checkpoint_template_mismatch",
            detail={"checkpoint_template": source.template_key, "job_template": template_key},
        )
    if base_model_id is not None and source.base_model_id != base_model_id:
        raise ValidationError(
            "Checkpoint baska bir taban modelden uretildi; adaptor bu "
            "mimarinin uzerine yuklenemez.",
            code="checkpoint_base_model_mismatch",
        )
    return checkpoint


async def _resolve_resume_checkpoint(
    session: AsyncSession, job: TrainingJob, checkpoint_id: uuid.UUID | None
) -> Checkpoint:
    run = await latest_run(session, job.id)
    if run is None:
        raise ConflictError("Bu job icin devam edilebilecek bir run yok.", code="no_run")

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
        raise ConflictError("Devam edilebilecek bir checkpoint bulunamadi.", code="no_checkpoint")
    return checkpoint


async def create_downscaled_retry(
    session: AsyncSession, job: TrainingJob, *, during_load: bool = False
) -> TrainingJob | None:
    """OOM sonrasi otomatik dusurme ile bir kez yeniden kuyruga alir (Bolum 8.3).

    `during_load`: bellek model yuklenirken yetmedi (ilk adimdan once); yeniden
    deneme yalnizca 4-bit yuklemeyle anlamlidir (bkz. `downscale_config`).
    """
    if job.retry_of_job_id is not None:
        log.info("training_job.retry_limit_reached", job_id=str(job.id))
        return None
    # Iptal istenmis is OOM ile bitse de (or. iptal checkpoint'ini yazarken)
    # yeniden kuyruga alinmaz: kullanici isi durdurmak istedi.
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
        # Kucultulmus ayar kaynaktan az bellek ister; kaynagin tahmini ust bir
        # sinirdir. Bos kalirsa bellek defteri isin ne kadar istedigini bilemezdi.
        estimated_vram_mb=job.estimated_vram_mb,
        tags=[*(job.tags or []), "auto-downscaled"],
        retry_of_job_id=job.id,
        # Taramanin denemesiyse yeniden deneme de ayni taramadadir: sonucu
        # siralamaya girer ve tarama o bitmeden "bitti" sayilmaz.
        sweep_id=job.sweep_id,
        training_backend=job.training_backend,
        requested_device_index=job.requested_device_index,
        # Yeniden deneme, kaynak isin BASLANGIC noktasini korur: devam
        # isiyse ayni checkpoint'ten, zincirleme isse ayni versiyonun
        # agirliklarindan. Aksi halde OOM sonrasi deneme sessizce sifirdan
        # (taban modelden) egitirdi.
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
    """`project_ids`: erisim kapsami (None = daraltma yok, yalnizca yonetici)."""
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
    """Bitmis bir egitimi koşulari, metrikleri, loglari ve dosyalariyla siler.

    Eskiden egitim silinemiyordu; bozuk ya da iptal edilmis bir egitim, kullandigi
    veri setini de silinemez birakiyordu (soy agaci korumasi). Silinmez:

    - bekleyen ya da kosan is (`job_active`): once iptal;
    - bir taramanin denemesi (`job_in_sweep`): taramayla birlikte yonetilir;
    - model versiyonu uretmis is (`job_has_model_versions`): versiyonun hangi
      egitimden geldigi kaybolurdu;
    - checkpoint'i degerlendirilmis is (`job_has_evaluations`): degerlendirme
      sonuclari cascade ile giderdi.

    Bu isle acilan ve baska kullanimi olmayan (versiyonu ve baska isi yok)
    model kaydi da silinir.
    """
    from app.models.evaluation import EvaluationRun
    from app.models.model import ModelVersion
    from app.services import storage

    if not job_state.is_terminal(job.status):
        raise ConflictError(
            "Bekleyen ya da kosan egitim silinemez; once iptal edin.",
            code="job_active",
            detail={"status": job.status},
        )
    if job.sweep_id is not None:
        raise ConflictError(
            "Bu egitim bir taramanin denemesi; taramayla birlikte yonetilir.",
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
            "Bu egitimden model versiyonu uretilmis; once versiyonu silin ya da egitimi tutun.",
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
            "Bu egitimin checkpoint'leri degerlendirilmis; once degerlendirmeleri silin.",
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
