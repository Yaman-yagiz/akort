"""Reprodüksiyon paketi (Bolum 6.4).

Her TrainingRun icin tek bir artifact olarak paketlenmis bilgiler:
git commit, pip freeze, cozumlenmis config, seed, kutuphane surumleri,
donanim, dataset hash'leri, sure ve VRAM olcumleri.

Paket zengindi ama bir HUKUM vermiyordu
---------------------------------------
Canli bir kosuda olculdu: `git.dirty: true` kaydedilmisti ve hicbir yerde
"bu kosu tekrarlanamaz" demiyordu. `image_ref` bir ETIKETTI
(`akort/training-text-classification:1`) - etiketler tasinir, ayni etiket
iki kosuda iki farkli imaji gosterebilir. Ve iki alan ayni anda GPU
iddia ediyordu:

    host.gpu_model            : ""             (ayardan gelen BEYAN)
    library_versions.gpu_name : "Apple Metal"  (konteyner icinde OLCUM)

Uc sorun da ayni kokten: paket olgulari topluyor ama onlardan bir sonuc
CIKARMIYORDU. Uc ay sonra bir sonuca donup "bunu yeniden uretebilir
miyim" diye soran kisi paketi okuyup kendi karar vermek zorundaydi.

Artik pakette `environment` blogu var ve uc hukumden birini veriyor:
tekrarlanabilir / en iyi caba / tekrarlanamaz. Hukum GEREKCELIDIR:
hangi olgunun hukmu dusurdugu yazili.
"""

from __future__ import annotations

import json
import platform
import subprocess
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import build_info
from app.core.config import settings
from app.core.logging import get_logger
from app.models.dataset import DatasetVersion
from app.models.model import BaseModelCatalog
from app.models.outputs import Artifact
from app.models.training import TrainingJob, TrainingRun
from app.services import storage

log = get_logger(__name__)


def _git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            # Sabit, kullanicidan gelmeyen git komutlari (Bolum 13.1).
            return (
                subprocess.run(  # noqa: S603
                    args, capture_output=True, text=True, timeout=5, check=False
                ).stdout.strip()
                or None
            )
        except Exception:
            return None

    commit = _run(["git", "rev-parse", "HEAD"])
    if commit is None:
        # Konteynerde `.git` yok: commit derlemede imaja yazilir
        # (core/build_info.py). Host'ta calisan worker depodan okur.
        return {**build_info.image_revision(), "branch": None, "source": "image"}
    dirty = _run(["git", "status", "--porcelain"])
    return {
        "commit": commit,
        "dirty": bool(dirty),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "source": "git",
    }


# Tekrarlanabilirlik hukumleri.
REPRODUCIBLE = "reproducible"
BEST_EFFORT = "best_effort"
NOT_REPRODUCIBLE = "not_reproducible"


def reconcile_accelerator(*, declared: str | None, versions: dict[str, Any]) -> dict[str, Any]:
    """Beyan edilen ve OLCULEN hizlandiriciyi tek bir olguya indirger.

    Iki alan vardi ve birbirini tutmuyordu. Hangisinin gecerli oldugu
    hicbir yerde yazili degildi - okuyan kisi tahmin etmek zorundaydi.

    Kural: OLCUM kazanir. Beyan bir ayardir, yanlis olabilir; olcum
    egitimin gercekten uzerinde kostugu donanimdir. Beyan silinmez,
    cunku ikisinin AYRILMASI da bir bilgidir (ornegin ayar guncellenmeden
    donanim degismis).
    """
    measured = (versions.get("gpu_name") or "").strip() or None
    declared = (declared or "").strip() or None
    if measured and declared:
        agreement = "match" if measured == declared else "mismatch"
    elif measured:
        agreement = "measured_only"
    elif declared:
        agreement = "declared_only"
    else:
        agreement = "unknown"
    return {
        "declared": declared,
        "measured": measured,
        "kind": versions.get("accelerator"),
        "capability": versions.get("gpu_capability"),
        "cuda": versions.get("cuda"),
        "cudnn": versions.get("cudnn"),
        "agreement": agreement,
        # Okuyan icin TEK cevap. Olcum varsa odur.
        "effective": measured or declared,
    }


def assess_reproducibility(
    *,
    git: dict[str, Any],
    image: dict[str, Any],
    versions: dict[str, Any],
    dataset: dict[str, Any],
    deterministic: bool,
    is_mock: bool,
    accelerator: dict[str, Any],
) -> dict[str, Any]:
    """Kosu yeniden uretilebilir mi: uc hukumden biri, gerekcesiyle.

    `blockers` hukmu `not_reproducible` yapar: onlarsiz kosu yeniden
    kurulamaz. `caveats` `best_effort`'a dusurur: kosu kurulabilir ama
    birebir ayni sayilar garanti edilemez.

    Ayrim onemli. "Tekrarlanabilir degil" ile "birebir ayni sayilari
    vermeyebilir" ayni sey degildir ve ikisini tek bir bayrakla
    gostermek, kullaniciyi ya gereksiz endiselendirir ya da yanlis
    guvende birakir.
    """
    blockers: list[str] = []
    caveats: list[str] = []

    if is_mock:
        blockers.append(
            "Bu bir mock kosudur: gercek egitim yapilmadi, uretilen "
            "agirliklar bir modeli temsil etmez."
        )
    if not git.get("commit"):
        blockers.append("Git commit'i saptanamadi; kaynak kodun hangi hali kostugu bilinmiyor.")
    if git.get("dirty"):
        blockers.append(
            "Calisma agaci kirliydi (islenmemis degisiklikler vardi). Commit "
            "tek basina kosan kodu geri getirmez."
        )
    if not dataset.get("content_hash"):
        blockers.append("Veri setinin icerik hash'i yok; ayni veri geri bulunamaz.")
    if not versions:
        blockers.append(
            "Konteyner kutuphane surumlerini bildirmedi; hangi torch/transformers "
            "surumunun kostugu bilinmiyor."
        )

    if not image.get("resolved"):
        caveats.append(
            "Imajin degismez kimligi cozulemedi"
            + (f" ({image['reason']})" if image.get("reason") else "")
            + "; yalnizca etiket kayitli ve etiketler tasinabilir."
        )
    elif not image.get("repo_digest"):
        caveats.append(
            "Imaj bir kayit defterine itilmemis: yerel kimligi (image_id) var, "
            "baska bir makineden cekilemez."
        )
    if image.get("resolved"):
        # Imaj kimligi kosan imaji sabitler; etiket ise imaj silinirse ayni
        # egitim kodunun hangi commit'ten yeniden derlenecegini soyler.
        if not image.get("revision"):
            caveats.append(
                "Egitim imajinda kaynak commit etiketi yok "
                f"({build_info.REVISION_LABEL}); imaj silinirse hangi koddan "
                "derlendigi bilinmez. Imajlari yeniden derleyin (make build-training)."
            )
        elif image.get("revision_dirty"):
            caveats.append(
                "Egitim imaji kirli bir calisma agacindan derlenmis; imaj silinirse "
                "commit'ten ayni kod yeniden derlenemez."
            )
    if not deterministic:
        caveats.append(
            "Deterministik kip kapaliydi: seed sabit ama kernel secimleri "
            "degisebilir; sayilar birebir ayni cikmayabilir."
        )
    if accelerator.get("agreement") == "mismatch":
        caveats.append(
            "Beyan edilen donanim ile olculen donanim ayni degil "
            f"(beyan: {accelerator.get('declared')}, olcum: {accelerator.get('measured')}); "
            "olcum esas alindi."
        )
    elif accelerator.get("agreement") == "unknown":
        caveats.append("Hizlandirici saptanamadi; ayni donanimda kosuldugu dogrulanamaz.")
    if not dataset.get("split_hash"):
        caveats.append("Split hash'i yok; ayni bolunmenin kullanildigi dogrulanamaz.")

    if blockers:
        verdict = NOT_REPRODUCIBLE
    elif caveats:
        verdict = BEST_EFFORT
    else:
        verdict = REPRODUCIBLE
    return {
        "verdict": verdict,
        "blockers": blockers,
        "caveats": caveats,
    }


def _host_info() -> dict[str, Any]:
    import psutil

    memory = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": psutil.cpu_count(logical=True),
        "ram_total_mb": int(memory.total / (1024 * 1024)),
        # BEYAN: ayardan gelir, bos olabilir. Olculen deger
        # `environment.accelerator.measured` altindadir; hangisinin
        # gecerli oldugunu `environment.accelerator.effective` soyler.
        "gpu_model_declared": settings.gpu_name or None,
        "gpu_vram_total_mb": settings.gpu_vram_total_mb,
    }


async def build_repro_package(
    session: AsyncSession,
    *,
    run: TrainingRun,
    job: TrainingJob,
    container_versions: dict[str, Any] | None = None,
    pip_freeze: str | None = None,
    image_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Repro bilgisini hesaplar, MinIO'ya yazar ve `repro_json`'a kaydeder."""
    dataset_version: DatasetVersion | None = None
    if job.dataset_version_id:
        dataset_version = (
            await session.execute(
                select(DatasetVersion).where(DatasetVersion.id == job.dataset_version_id)
            )
        ).scalar_one_or_none()

    base_model: BaseModelCatalog | None = None
    if job.base_model_id:
        base_model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == job.base_model_id)
            )
        ).scalar_one_or_none()

    versions = container_versions or {}
    image_ref = versions.get("image_ref")
    image = dict(image_fingerprint or {"ref": image_ref, "resolved": False, "reason": "sorulmadi"})
    git = _git_info()
    dataset_block = {
        "version_id": str(job.dataset_version_id) if job.dataset_version_id else None,
        "content_hash": dataset_version.content_hash if dataset_version else None,
        "split_hash": dataset_version.split_hash if dataset_version else None,
        "row_count": dataset_version.row_count if dataset_version else None,
    }
    accelerator = reconcile_accelerator(declared=settings.gpu_name, versions=versions)
    deterministic = bool((job.config_json or {}).get("deterministic", False))

    repro: dict[str, Any] = {
        "run_id": str(run.id),
        "job_id": str(job.id),
        "template": {"key": job.template_key, "version": job.template_version},
        "git": git,
        "image_ref": image_ref,
        # Ortamin TEK yerde toplanmis kimligi ve tekrarlanabilirlik hukmu.
        "environment": {
            "image": image,
            "accelerator": accelerator,
            "model_ref": versions.get("model_ref"),
            "reproducibility": assess_reproducibility(
                git=git,
                image=image,
                versions=versions,
                dataset=dataset_block,
                deterministic=deterministic,
                is_mock=bool(run.is_mock),
                accelerator=accelerator,
            ),
        },
        "config": job.config_json,
        "seed": run.seed,
        "deterministic": deterministic,
        "library_versions": versions,
        "host": _host_info(),
        "dataset": dataset_block,
        "base_model": {
            "key": base_model.key if base_model else None,
            "hf_id": base_model.hf_id if base_model else None,
            "license": base_model.license if base_model else None,
        },
        "measurements": {
            "duration_seconds": run.duration_seconds,
            "peak_vram_mb": run.peak_vram_mb,
            "peak_host_ram_mb": run.peak_host_ram_mb,
            "avg_gpu_utilization": run.avg_gpu_utilization,
            "total_steps": run.total_steps,
            "final_metrics": run.final_metrics_json,
        },
        "mlflow_run_id": run.mlflow_run_id,
        "is_mock": run.is_mock,
    }

    prefix = f"runs/{run.id}/repro"
    payload = json.dumps(repro, indent=2, ensure_ascii=False, default=str).encode()
    digest = await storage.put_bytes(
        settings.s3_bucket_artifacts,
        f"{prefix}/repro.json",
        payload,
        content_type="application/json",
    )
    if pip_freeze:
        await storage.put_bytes(
            settings.s3_bucket_artifacts,
            f"{prefix}/pip-freeze.txt",
            pip_freeze.encode(),
            content_type="text/plain",
        )
    await storage.put_bytes(
        settings.s3_bucket_artifacts,
        f"{prefix}/config.json",
        json.dumps(job.config_json, indent=2, ensure_ascii=False).encode(),
        content_type="application/json",
    )

    run.repro_json = repro
    existing = (
        await session.execute(
            select(Artifact).where(Artifact.run_id == run.id, Artifact.type == "repro")
        )
    ).scalar_one_or_none()
    if existing is None:
        session.add(
            Artifact(
                run_id=run.id,
                type="repro",
                name="Reprodüksiyon paketi",
                s3_key=f"{prefix}/repro.json",
                bucket=settings.s3_bucket_artifacts,
                size_bytes=len(payload),
                sha256=digest,
                content_type="application/json",
                metadata_json={"files": ["repro.json", "config.json", "pip-freeze.txt"]},
            )
        )
    await session.flush()
    log.info("repro.package_written", run_id=str(run.id))
    return repro
