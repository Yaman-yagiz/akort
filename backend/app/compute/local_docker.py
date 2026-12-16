"""`local-docker` ComputeProvider.

Egitim konteynerini yerel Docker daemon'i uzerinde calistirir. Docker soketi
YALNIZCA worker container'ina baglanir; API container'i Docker'a erismez.

Guvenlik: konteyner komutu kullanicidan gelmez. `image_ref` ve `entrypoint`
repoda versiyonlanmis sablon registry'sinden okunur ve burada allowlist'e
karsi dogrulanir. Imaj HICBIR ZAMAN cekilmez (pull): allowlist'teki adlar
yerel derleme etiketleridir ve bir kayit defterinde ayni adli bir imaj
baskasina ait olabilir.

Docker-out-of-Docker: worker kendisi bir konteynerdir ve is dizinini kendi
dosya sistemine yazar; egitim konteynerini baslatan daemon ise HOST dosya
sistemini gorur. Bind yolu iki tarafta ayni degilse daemon sessizce BOS ve
root sahipli bir dizin baglar (BUG-DEPLOY-2). Is dizininin nasil baglandigi
`_workspace_mounts` icinde anlatilir.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections import deque
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

from app.compute import egress
from app.compute.base import (
    CANCEL_CRASH_MESSAGE,
    CANCEL_SIGNAL_MESSAGE,
    EXIT_CANCELLED,
    EXIT_CODE_TO_ERROR,
    EXIT_SUCCESS,
    ComputeProvider,
    GpuSample,
    LaunchResult,
    LineAssembler,
    NodeInfo,
    RunOutcome,
    RunSpec,
    Workload,
    cancel_signal_reason,
)
from app.core import build_info
from app.core.config import settings
from app.core.logging import get_logger
from app.services import gpu_devices, nvml_telemetry, scoped_credentials, training_backend
from app.services.credentials import hf_token_for

log = get_logger(__name__)

# Docker'a giden uzun istekler arada bir yeniden kurulur. Worker Docker'a
# soket vekiliyle (docker-proxy, HAProxy `timeout client/server 10m`) erisir:
# veri akmayan bir istek 10. dakikada kesilir. Canli (2026-10-09): 10 dakikayi
# asan yeniden siralayici egitiminde `container.wait` "Response ended
# prematurely" ile koptu, calisan is `orphaned` sayildi.
WAIT_POLL_SECONDS = 240
# Log akisi koparsa (konteyner hala calisirken) son satirdan biraz oncesinden
# yeniden baglanilir; ortusen satirlar son satirlarla karsilastirilip atlanir.
LOG_RECONNECT_OVERLAP_SECONDS = 2.0
LOG_DEDUPE_LINES = 200
LOG_RECONNECT_PAUSE_SECONDS = 1.0

CONTAINER_WORKSPACE = "/workspace"
# Paylasilan HF onbelleginin egitim konteynerindeki yeri.
CONTAINER_HF_HOME = "/cache/hf"
# Paylasilan onbellek yoksa: kosunun kendi is dizini (uid 1000 yazabilir).
RUN_LOCAL_HF_HOME = f"{CONTAINER_WORKSPACE}/cache/hf"

# Named volume alt dizini (VolumeOptions.Subpath) Docker Engine 26 / API
# 1.45 ile geldi. Daha eski bir daemon alani sessizce YOK SAYAR ve volume'un
# TAMAMINI baglar: egitim `/workspace/config.json`'u bulamaz, ustelik baska
# kosularin dizinlerini gorur. Bu yuzden surum launch aninda denetlenir.
MIN_SUBPATH_API_VERSION = (1, 45)

# Bellek kapisinin yoklama araligi (sn).
MEMORY_POLL_SECONDS = 5.0


class MemoryHeadroomError(RuntimeError):
    """Host'ta konteyner baslatmaya yetecek bos bellek yok."""


def allowed_images() -> set[str]:
    """Calistirilabilecek imajlarin TEK listesi (M5, BUG-DEPLOY-5).

    Eskiden export imajlari burada elle yaziliyordu ve iki imaj eksikti:
    Hugging Face Hub export'u ve RAG indeksleme "allowlist'te degil" ile
    reddediliyordu. Liste artik imaji KULLANAN yerlerden toplanir: sablon
    registry'si, export hedefleri ve RAG indeksleme.
    """
    from app.services.exports import EXPORT_IMAGES
    from app.templates import all_templates
    from app.workers.rag_runner import RAG_INDEX_IMAGE

    images = {t.image_ref for t in all_templates()}
    # Unsloth arka ucunun imajlari (ayni betik, hizlandirilmis bagimlilik).
    images.update(training_backend.unsloth_images())
    images.update(EXPORT_IMAGES.values())
    images.add(RAG_INDEX_IMAGE)
    # Cikarim oturumu (vLLM): export-vllm-check ile ayni derleme, ikinci etiket.
    images.add(settings.inference_vllm_image)
    # Istege bagli ikinci motor (TensorRT-LLM).
    images.add(settings.inference_trtllm_image)
    # GGUF motoru (llama.cpp; yerel modeller).
    images.add(settings.inference_llamacpp_image)
    return images


def _run_subpath(workspace_path: str) -> str:
    """Is dizininin `host_workspace_root` altindaki goreli yolu."""
    root = os.path.abspath(settings.host_workspace_root)
    relative = os.path.relpath(os.path.abspath(workspace_path), root)
    if relative in {".", ".."} or relative.startswith(".." + os.sep):
        raise ValueError(f"Is dizini {root} altinda degil: {workspace_path}")
    return relative.replace(os.sep, "/")


def _hf_cache_mount() -> Any | None:
    """Kosular arasinda paylasilan model onbellegi (M3, BUG-DEPLOY-3).

    `training_hf_cache_volume` bir named volume adi ya da mutlak bir host
    yoludur. Eskiden egitim konteynerine `HF_HOME=/cache/hf` geciriliyor ama
    o yol BAGLANMIYORDU: uid 1000 `/cache`'i yaratamadigi icin model
    indirme `PermissionError` ile dusuyordu.
    """
    from docker.types import Mount

    source = settings.training_hf_cache_volume.strip()
    if not source:
        return None
    if source.startswith("/"):
        return Mount(target=CONTAINER_HF_HOME, source=source, type="bind")
    return Mount(target=CONTAINER_HF_HOME, source=source, type="volume")


# Motorlarin calisirken derledigi cekirdeklerin dizini (Dockerfile.trtllm ve
# Dockerfile.vllm bu dizini uid 1000'e ait acar).
ENGINE_CACHE_DIR = "/cache/engine"
# Imajin onbellek dizinini (uid 1000) tasidigini bildiren etiket (Dockerfile.vllm,
# Dockerfile.trtllm).
ENGINE_CACHE_LABEL = "org.akort.engine-cache"
# Images built before the rename (DaVinci -> Akort) carry the old label. They keep
# the cache until they are rebuilt.
LEGACY_ENGINE_CACHE_LABELS = ("org.davinci.engine-cache",)
TRTLLM_TEMPLATE = "inference-tensorrt-llm"
VLLM_TEMPLATE = "inference-vllm"
ENGINE_CACHE_TEMPLATES = frozenset({TRTLLM_TEMPLATE, VLLM_TEMPLATE})
# Onbellek bagliyken derleyicilerin yazacagi yerler (yoksa salt okunur kokte
# $HOME tmpfs'i: her oturum sifirdan derler).
ENGINE_CACHE_ENV = {
    "VLLM_CACHE_ROOT": f"{ENGINE_CACHE_DIR}/vllm",
    "TRITON_CACHE_DIR": f"{ENGINE_CACHE_DIR}/triton",
    "TORCHINDUCTOR_CACHE_DIR": f"{ENGINE_CACHE_DIR}/inductor",
    "FLASHINFER_WORKSPACE_BASE": ENGINE_CACHE_DIR,
    # CUDA surucusunun PTX'ten derledigi cekirdekler (varsayilan ~/.nv, tmpfs).
    "CUDA_CACHE_PATH": f"{ENGINE_CACHE_DIR}/nv",
    "CUDA_CACHE_MAXSIZE": str(4 * 2**30),
}


def _engine_cache_mounts(spec: RunSpec, image_labels: dict[str, str] | None) -> list[Any]:
    """Cikarim oturumuna kalici cekirdek onbellegi; diger islere hicbir sey.

    Bos birim imajdaki dizinin sahipligini (uid 1000) alir. Onbellek yoksa her
    oturum yeniden derler: TensorRT-LLM FlashInfer cekirdeklerini, vLLM
    torch.compile ve Triton cekirdeklerini, CUDA surucusu PTX'i. Canli
    (2026-10-14, Spark): Qwen2.5-0.5B vLLM oturumu derlemeyle 135 sn'de hazir
    oldu; torch.compile onbellekten gelince 120 sn (CUDA grafik yakalama 60 sn
    surucu derlemesi); surucu onbellegi de kalici olunca saf vLLM 114 -> 39 sn.

    Birim yalnizca dizini tasidigini etiketiyle (`ENGINE_CACHE_LABEL`) bildiren
    imaja baglanir. Dizin olmayan eski imajda Docker yeni birimi root sahipliginde
    acar ve motor ilk derlemede `PermissionError` ile duser (canli, 2026-10-15,
    Arch: 13 Ekim'de derlenmis vLLM imaji). Oturum o zaman onbelleksiz acilir;
    imaj yeniden derlenince onbellek gelir.
    """
    from docker.types import Mount

    volume = settings.inference_engine_cache_volume.strip()
    if spec.template_key not in ENGINE_CACHE_TEMPLATES or not volume:
        return []
    labels = image_labels or {}
    declared = {labels.get(key) for key in (ENGINE_CACHE_LABEL, *LEGACY_ENGINE_CACHE_LABELS)}
    if ENGINE_CACHE_DIR not in declared:
        log.warning(
            "local_docker.engine_cache_skipped",
            image=spec.image_ref,
            reason="imaj onbellek dizinini tasimiyor; yeniden derleyin (make build-export)",
        )
        return []
    return [Mount(target=ENGINE_CACHE_DIR, source=volume, type="volume")]


def _workspace_mounts(workspace_path: str) -> list[Any]:
    """Is dizini ve (varsa) HF onbellegi baglantilari (M2, BUG-DEPLOY-2).

    Iki kip:

    1. `training_workspace_volume` dolu (compose varsayilani): worker is
       dizinini bu named volume'e yazar; egitim konteynerine AYNI volume'un
       kosu alt dizini baglanir (VolumeOptions.Subpath, Docker Engine >= 26).
       Konteyner yalnizca kendi kosusunu gorur.
    2. Bos: `host_workspace_root` host'ta da ayni mutlak yoldadir (worker
       host uzerinde ya da infra/docker-compose.datadir.yml ile ayni yola
       baglanmis). Yol dogrudan bind edilir. Mount API'si kullanilir: host'ta
       olmayan kaynak SESSIZCE yaratilmaz, launch acik bir hatayla duser.
    """
    from docker.types import Mount

    volume = settings.training_workspace_volume.strip()
    if volume:
        mount = Mount(target=CONTAINER_WORKSPACE, source=volume, type="volume")
        # docker-py 7.1 Subpath parametresini tanimaz; alan API'ye dogrudan gecer.
        mount["VolumeOptions"] = {"Subpath": _run_subpath(workspace_path)}
        mounts = [mount]
    else:
        mounts = [Mount(target=CONTAINER_WORKSPACE, source=workspace_path, type="bind")]
    cache = _hf_cache_mount()
    if cache is not None:
        mounts.append(cache)
    return mounts


def local_model_mounts() -> list[Any]:
    """Yerel model dizinleri (GitHub #4): host'taki AYNI yolla, salt okunur.

    Katalogdaki `local_path` host yoludur; API ve worker'lar dizini ayni yolla
    gorur (infra/docker-compose.localmodels.yml). Is konteyneri de ayni yolla
    gorunce yol her yerde gecerlidir. Salt okunur: egitim, oturum ve
    degerlendirme kullanicinin modelini degistiremez. Var olmayan dizin
    baglanmaz (Docker onu root sahipliginde yaratirdi).
    """
    from docker.types import Mount

    mounts = []
    for raw in (settings.local_models_dir, settings.ollama_models_dir):
        path = (raw or "").strip()
        if path.startswith("/") and os.path.isdir(path):
            mounts.append(Mount(target=path, source=path, type="bind", read_only=True))
    return mounts


def _uses_subpath(mounts: list[Any]) -> bool:
    return any((mount.get("VolumeOptions") or {}).get("Subpath") for mount in mounts)


def _api_version_tuple(raw: Any) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in str(raw).split("."))
    except (TypeError, ValueError):
        return None


# Butun is imajlari uid 1000 `trainer` ile kosar (training/docker/ensure_trainer_user.sh).
TRAINER_UID = 1000
TRAINER_HOME = "/home/trainer"


def job_log_config() -> dict[str, Any]:
    """Is konteynerinin log dondurmesi: en fazla `job_log_max_size` x `job_log_max_file`.

    Daemon varsayilani (json-file, sinirsiz) uzun bir egitimin ya da gunlerce
    acik bir cikarim oturumunun logunu diskte biriktirir. Kosucu logu akista
    okuyup arsivler; dondurme ona dokunmaz.
    """
    return {
        "type": "json-file",
        "config": {
            "max-size": settings.job_log_max_size,
            "max-file": str(settings.job_log_max_file),
        },
    }


def job_container_hardening() -> dict[str, Any]:
    """Is konteynerinin kacis yuzeyini daraltan Docker secenekleri (P7).

    - IPC ozel: konteyner host'un paylasilan bellek alanini (ve onu host IPC
      ile paylasan baska konteynerleri) gormez; /dev/shm `job_shm_size`.
    - Butun Linux yetkileri dusurulur. Imajlar root olmadan kosar; GPU
      erisimi yetki degil aygit baglamadir.
    - `no-new-privileges`: setuid ikilileriyle yetki yukseltilemez.
    - Surec/is parcacigi tavani: surec bombasi host'u dusuremez.
    - Salt okunur kok: kotu kod imaja ya da kutuphanelere bir sey yazamaz;
      yazilabilir yerler bagli is dizini, HF onbellegi, /tmp ve $HOME (tmpfs).
      tmpfs'ler `exec` ile baglanir: Docker `exec` yazilmazsa kendiliginden
      `noexec` ekler ve Triton derledigi modulu (~/.triton/cache/*.so)
      yukleyemez. Canli (Arch, RTX 4060): vLLM oturumu "failed to map
      segment from shared object" ile acilmiyordu.
    """
    options: dict[str, Any] = {
        "ipc_mode": "private",
        "shm_size": settings.job_shm_size,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "pids_limit": settings.job_pids_limit,
    }
    if settings.job_read_only_rootfs:
        size = settings.job_tmpfs_size
        options["read_only"] = True
        options["tmpfs"] = {
            # Konteynerin kendi /tmp'si (tmpfs); host dizini degil.
            "/tmp": f"rw,exec,nosuid,nodev,size={size},mode=1777",  # noqa: S108
            TRAINER_HOME: (
                f"rw,exec,nosuid,nodev,size={size},uid={TRAINER_UID},gid={TRAINER_UID},mode=0755"
            ),
        }
    return options


def container_hf_home() -> str:
    """Egitim konteynerinin HF_HOME'u: paylasilan onbellek ya da kosu dizini."""
    return CONTAINER_HF_HOME if settings.training_hf_cache_volume.strip() else RUN_LOCAL_HF_HOME


def job_resource_env(
    spec: RunSpec, *, unified_memory: bool, cuda_fraction: float | None = None
) -> dict[str, str]:
    """Is konteynerinin bellek guvenligi ayarlari (training/common/memory_guard.py).

    Birlesik bellekte (DGX Spark) CUDA tahsisi cgroup'a sayilmaz; sinir
    surecin kendisinde, torch uzerinden konur. Ayar kapaliysa (0) tavan
    degiskeni gecirilmez ve betik davranisi degismez.

    `cuda_fraction`: acik cikarim oturumlari varken hesaplanmis tavan
    (`services/inference.job_memory_cap`); verilmezse ayardaki tavan.
    """
    env: dict[str, str] = {
        "MTP_VLLM_GPU_MEMORY_UTILIZATION": f"{settings.vllm_gpu_memory_utilization:g}",
        "MTP_HOST_MEMORY_RESERVE_MB": str(settings.training_host_memory_reserve_mb),
        "MTP_UNIFIED_MEMORY": "1" if unified_memory else "0",
    }
    if settings.training_job_malloc_mmap_threshold > 0:
        # Serbest kalan buyuk tamponlar hemen geri verilir (ayarin yorumu).
        env["MALLOC_MMAP_THRESHOLD_"] = str(settings.training_job_malloc_mmap_threshold)
    if unified_memory:
        # hf_xet indirme tamponlarini makinenin belleginden turetir; birlesik
        # bellekte GPU isine ve oturuma cgroup siniri konmadigindan tampon
        # 128 GB'a gore buyur. Canli (2026-10-14, Spark): Qwen3-8B indirirken
        # anon 10,6 GB; ayarla Qwen2.5-3B 4,8 -> 2,9 GB, sure ayni.
        env["HF_XET_DISABLE_MEMORY_DERIVED_DOWNLOAD_BUFFERS"] = "1"
    fraction = settings.training_cuda_memory_fraction if cuda_fraction is None else cuda_fraction
    if spec.gpu_required and fraction > 0:
        env["MTP_CUDA_MEMORY_FRACTION"] = f"{fraction:g}"
    return env


INFERENCE_TEMPLATE_PREFIX = "inference-"
# vLLM oturumunun host RAM'i (cgroup anon + shmem): motor, derleme isleri, CUDA
# graf yakalama. Olculdu (2026-10-13, RTX 4060, Qwen2.5-1.5B + LoRA): yukleme
# tepesi 2.958 MB, calisirken 2.960 MB. Otomatik sinir (bos bellek - pay)
# bunun altindaysa motor yuklenirken OOMKilled olur; oturum baslatilmaz.
VLLM_SESSION_HOST_MIN_MB = 3200
VLLM_IMAGE_PREFIX = "akort/inference-vllm"
# vLLM-ready disa aktarim modeli ayni motorla acip dogrular; ayni host RAM'i ister.
# Canli (Arch, 2026-10-25, masaustu acik): bos bellek 3.399 MB, otomatik sinir
# 2.048 MB; dogrulama bellek yetersizliginden dustu. Kural yalnizca oturumdaydi.
VLLM_EXPORT_CHECK_IMAGE_PREFIX = "akort/export-vllm-check"


class HostMemoryTooLow(RuntimeError):
    """Oturumun host RAM ihtiyaci otomatik sinira sigmiyor; konteyner acilmadi."""


def session_host_min_mb(spec: RunSpec) -> int | None:
    """Oturum motorunun (ya da vLLM-ready dogrulamasinin) yuklenirken istedigi host
    RAM (MB); bilinmiyorsa None.

    Yurutucu modele gore hesaplayabildiyse `host_memory_min_mb` verir
    (TensorRT-LLM agirliklari once CPU bellegine yukler); vLLM'de olculmus sabit.
    """
    if spec.image_ref.startswith(VLLM_EXPORT_CHECK_IMAGE_PREFIX):
        return VLLM_SESSION_HOST_MIN_MB
    if not spec.template_key.startswith(INFERENCE_TEMPLATE_PREFIX):
        return None
    explicit = (spec.config or {}).get("host_memory_min_mb")
    if isinstance(explicit, int | float) and not isinstance(explicit, bool) and explicit > 0:
        return int(explicit)
    if spec.image_ref.startswith(VLLM_IMAGE_PREFIX):
        return VLLM_SESSION_HOST_MIN_MB
    return None


def assert_session_host_memory(
    spec: RunSpec, memory_limit: int | None, limit_source: str, available_mb: int | None
) -> None:
    """Oturum motoru otomatik sinirla yuklenemeyecekse `HostMemoryTooLow`.

    Sabit sinir (yoneticinin karari) ve kapali sinir denetlenmez; egitim ve
    pooling oturumlari bu kuralin disindadir.
    """
    required = session_host_min_mb(spec)
    if (
        memory_limit is None
        or limit_source != "otomatik"
        or required is None
        or memory_limit >= required
    ):
        return
    if spec.template_key == TRTLLM_TEMPLATE:
        subject = "TensorRT-LLM oturumu"
    elif spec.image_ref.startswith(VLLM_EXPORT_CHECK_IMAGE_PREFIX):
        subject = "vLLM-ready dogrulamasi"
    else:
        subject = "vLLM oturumu"
    raise HostMemoryTooLow(
        f"{subject} ~{required} MB host RAM ister; ise verilebilecek "
        f"bos bellek {memory_limit} MB (bos {available_mb} MB, pay "
        f"{settings.training_job_memory_headroom_mb} MB). Diger uygulamalari kapatip "
        "yeniden deneyin ya da TRAINING_JOB_MEMORY_LIMIT_MB ile sabit bir sinir verin."
    )


# Ayirmanin uzerine CUDA tavanina konan pay: tahmin her durumu karsilamaz (Spark,
# 2026-10-14: paketli 32k token'da olculen tepe tahminin 1,25 kati).
RESERVATION_CAP_HEADROOM = 1.3
# Egitim betigi bunun altindaki tavani bu degere yukseltir (memory_guard
# MIN_FRACTION); platformun kaydettigi tavan da betigin uyguladigiyla ayni olsun.
RESERVATION_CAP_FLOOR = 0.05


async def reserved_cuda_fraction(spec: RunSpec, *, unified_memory: bool) -> float | None:
    """Bu isin CUDA tavani: acik oturumlar ve (coklu yuvada) isin kendi ayirmasi.

    Oturum bellegin bir payini KALICI tutar; sonraki is o pay kadar az bellekle
    baslar, yer yoksa nedeniyle reddedilir. Bellek defteri etkinse (birden fazla
    is ayni anda) is kendi ayirmasinin biraz uzerinde bir tavan alir: tahminini
    asan is yalnizca kendisi OOM ile duser, yanindaki islerin bellegini yemez.
    Ikisi de yoksa None (ayardaki tavan).
    """
    if not spec.gpu_required or spec.template_key.startswith(INFERENCE_TEMPLATE_PREFIX):
        return None
    from app.db.session import session_scope
    from app.services import admission, inference

    async with session_scope() as session:
        # Oturum paylari ve ayirma isin kendi kartinin bellegine gore.
        reserved = await inference.resident_fraction(session, device_index=spec.device_index)
        total_mb = (
            await admission.device_total_mb(session, spec.device_index)
            if spec.memory_reservation_mb
            else 0
        )
    caps: list[float] = []
    if reserved > 0:
        session_cap = inference.job_memory_cap(
            settings.training_cuda_memory_fraction, reserved, unified_memory=unified_memory
        )
        if session_cap is not None:
            caps.append(session_cap)
    if spec.memory_reservation_mb and total_mb > 0:
        own = min(
            0.95,
            max(
                RESERVATION_CAP_FLOOR,
                spec.memory_reservation_mb * RESERVATION_CAP_HEADROOM / total_mb,
            ),
        )
        configured = settings.training_cuda_memory_fraction
        caps.append(round(min(configured, own) if configured > 0 else own, 4))
    return min(caps) if caps else None


# Otomatik host RAM sinirinin tabani (MB). Bos bellek bunun altindaysa da
# konteyner bu kadarla baslar: kucuk isler (tablo, kisa gomme) yine calisir.
JOB_MEMORY_LIMIT_FLOOR_MB = 2048


def job_memory_limit_mb(
    spec: RunSpec, *, unified_memory: bool, available_mb: int | None
) -> tuple[int | None, str]:
    """Is konteynerinin host RAM siniri (MB, cgroup) ve nereden geldigi.

    Sira: GPU istemeyen isin kendi siniri (Spark'ta GGUF icin 48 GB) ->
    birlesik bellekte GPU isi (sinir yok: cgroup CUDA tahsisini sinirlamaz,
    `MTP_CUDA_MEMORY_FRACTION` gecerli) -> `training_job_memory_limit_mb`
    (0 kapali, >0 sabit, -1 otomatik). Otomatik sinir konteyner baslarken
    gorulen bos bellektir eksi pay: daha fazlasini isteyen is, host'u
    (MinIO, PostgreSQL, masaustu) bellek baskisina sokmadan kendi
    cgroup'unda durdurulur.
    """
    cpu_limit = settings.training_cpu_job_memory_limit_mb
    if not spec.gpu_required and cpu_limit > 0:
        return cpu_limit, "cpu-isi"
    if spec.gpu_required and unified_memory:
        return None, "birlesik-bellek"
    return configured_job_memory_limit_mb(available_mb)


def configured_job_memory_limit_mb(available_mb: int | None) -> tuple[int | None, str]:
    """`training_job_memory_limit_mb` ayarinin verdigi sinir (birlesik bellek disi).

    On kontrol de ayni sinirla karsilastirir (Unsloth'un host RAM'i).
    """
    configured = settings.training_job_memory_limit_mb
    if configured == 0:
        return None, "kapali"
    if configured > 0:
        return configured, "sabit"
    if available_mb is None:
        return None, "olculemedi"
    room = available_mb - settings.training_job_memory_headroom_mb
    return max(JOB_MEMORY_LIMIT_FLOOR_MB, room), "otomatik"


def available_memory_mb() -> int:
    """Host'un bos bellegi (MemAvailable). Konteyner icinde de host degeridir."""
    import psutil

    return int(psutil.virtual_memory().available / (1024 * 1024))


def job_memory_mb(stats: dict[str, Any]) -> int | None:
    """`docker stats` ciktisindan konteynerin anon + shmem bellegi (MB).

    `usage` geri kazanilabilir dosya onbellegini de sayar (veri seti ve
    checkpoint okumalari); sinira dayanan is onu bosaltir, bu yuzden olcum
    disidir. cgroup v2 `anon`, v1 `rss` adini kullanir. Alan yoksa None.
    """
    values = (stats.get("memory_stats") or {}).get("stats") or {}
    anon = values.get("anon", values.get("rss"))
    if not isinstance(anon, int | float):
        return None
    shmem = values.get("shmem")
    total = anon + (shmem if isinstance(shmem, int | float) else 0)
    return int(total // (1024 * 1024))


async def wait_for_memory_headroom(
    *,
    needed_mb: int | None = None,
    timeout_seconds: int | None = None,
    poll_seconds: float = MEMORY_POLL_SECONDS,
) -> int | None:
    """MemAvailable esigi (S6). Kapali ise None, aciksa gorulen bos bellek.

    Birlesik bellekte bir GGUF donusumu (tam model fp16 CPU belleginde) ya da
    RAG gommesi egitimle ayni havuzu kullanir; yetersiz bellekle baslayan
    ikinci is Python OOM'u yerine host'u kilitleyebilir. Esik altinda
    konteyner BASLATILMAZ: esik asilana kadar beklenir, sure dolarsa acik
    bir hata doner ve is `failed` olur.
    """
    threshold = settings.training_min_mem_available_mb if needed_mb is None else needed_mb
    if threshold <= 0:
        return None
    limit = settings.training_memory_wait_seconds if timeout_seconds is None else timeout_seconds
    deadline = time.monotonic() + max(0, limit)
    while True:
        available = await asyncio.to_thread(available_memory_mb)
        if available >= threshold:
            return available
        if time.monotonic() >= deadline:
            raise MemoryHeadroomError(
                f"Host'ta bos bellek {available} MB; konteyner baslatmak icin en az "
                f"{threshold} MB gerekir (TRAINING_MIN_MEM_AVAILABLE_MB). Birlesik "
                "bellekte calisan baska bir is (egitim, GGUF, RAG) bitince yeniden deneyin."
            )
        log.info("local_docker.waiting_for_memory", available_mb=available, needed_mb=threshold)
        await asyncio.sleep(poll_seconds)


# Docker sinyalle olen surecin kodunu 128 + sinyal olarak bildirir.
_SIGNAL_EXIT_BASE = 128
_SIGKILL = 9
_SIGTERM = 15


def cancelled_outcome(
    exit_code: int, *, grace_seconds: int, detail: dict[str, Any]
) -> RunOutcome | None:
    """Iptal istenmis konteynerin sonu; iptal kurali gerekmiyorsa None.

    `local_process.outcome_for_exit` ile ayni kural (BUG-27). Konteyner
    SIGTERM'e sure icinde yanit vermezse Docker SIGKILL gonderir ve kod 137
    olur; eskiden bu `runtime` hatasi yaziliyordu ve iptal edilen is
    "basarisiz" gorunuyordu. Kod 0 ya da 3 ise surec ne dediyse odur; baska
    bir kodla cikis iptal sirasinda cokmedir ve oyle yazilir.
    """
    if exit_code in {EXIT_SUCCESS, EXIT_CANCELLED}:
        return None
    signal_number = exit_code - _SIGNAL_EXIT_BASE
    if signal_number in {_SIGKILL, _SIGTERM}:
        forced = signal_number == _SIGKILL
        cancelled_code, _ = EXIT_CODE_TO_ERROR[EXIT_CANCELLED]
        reason = cancel_signal_reason(
            forced=forced, grace_seconds=grace_seconds, signal_number=signal_number
        )
        return RunOutcome(
            exit_code=EXIT_CANCELLED,
            error_code=cancelled_code,
            error_message=CANCEL_SIGNAL_MESSAGE.format(reason=reason),
            detail={
                **detail,
                "raw_exit_code": exit_code,
                "forced_kill": forced,
                "signal": signal_number,
            },
        )
    error_code, _ = EXIT_CODE_TO_ERROR.get(exit_code, (None, None))
    return RunOutcome(
        exit_code=exit_code,
        error_code=error_code or "runtime",
        error_message=CANCEL_CRASH_MESSAGE.format(code=exit_code),
        detail={**detail, "raw_exit_code": exit_code, "during_cancel": True},
    )


def _still_running(container: Any) -> bool:
    """Konteyner hala calisiyor mu (durumu tazeleyerek). Silinmisse hayir."""
    try:
        container.reload()
    except Exception as exc:
        import docker.errors

        if isinstance(exc, docker.errors.NotFound):
            return False
        raise
    return str(getattr(container, "status", "")) in {"created", "running", "restarting", "paused"}


class LocalDockerProvider(ComputeProvider):
    kind = "local-docker"

    def __init__(self) -> None:
        self._client: Any | None = None
        self._nvml_ready = False
        # Son dugum olcumunde bellek birlesik miydi (GB10). Konteynere
        # iletilir; vLLM orani buna gore hesaplanir.
        self._unified_memory = False
        # Iptal istenen konteynerler -> durdurma suresi (sn). `wait` sinyalle
        # olumu buna bakarak "iptal edildi" sayar.
        self._cancel_grace: dict[str, int] = {}

    # --- Docker istemcisi --------------------------------------------------

    def _docker(self) -> Any:
        if self._client is None:
            import docker

            self._client = docker.from_env()
        return self._client

    async def _run_sync(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(fn, *args, **kwargs)

    # --- Node bilgisi ------------------------------------------------------

    async def describe_node(self) -> NodeInfo:
        import psutil

        hostname = os.environ.get("NODE_HOSTNAME", "local-docker-node-0")
        gpu_model: str | None = settings.gpu_name or None
        vram_total = settings.gpu_vram_total_mb
        driver_version: str | None = None
        cuda_version: str | None = None
        # NVML yoksa GPU sayisi UYDURULMAZ (BUG-DEPLOY-16: eskiden `or 1` ile
        # GPU'suz konteyner "1 GPU" gorunuyordu).
        gpu_count = 0
        meta: dict[str, Any] = {"docker": True}

        nvml = self._nvml()
        found = await asyncio.to_thread(nvml_telemetry.snapshot, nvml) if nvml else None
        if found is not None:
            driver_version = found.driver_version
            cuda_version = found.cuda_version
            gpu_count = len(found.devices)
            if found.devices:
                device = found.devices[0]
                gpu_model = gpu_devices.model_name(found.devices)
                # Tek is tek kartta kosar: dugumun bellegi en buyuk kartinki.
                # Kartlarin her biri envanterde (`devices`) ayri durur.
                sizes = [d.memory_total_mb for d in found.devices if d.memory_total_mb]
                if sizes:
                    vram_total = max(sizes)
                self._unified_memory = device.unified_memory
                meta.update(
                    {
                        "backend": "cuda",
                        "unified_memory": device.unified_memory,
                        "memory_source": device.memory_source,
                        "compute_capability": device.compute_capability,
                        "devices": gpu_devices.inventory(found.devices),
                    }
                )

        # Hazir Unsloth imajlari: egitim arka ucu secimi (auto/unsloth) bunu
        # okur. Imaj yoksa Unsloth secilmez ya da is kuyruga alinmaz;
        # konteyner baslatilirken "imaj yok" ile dusmek yerine.
        meta["unsloth_images"] = await self._present_images(training_backend.unsloth_images())
        # Hazir cikarim motorlari: TensorRT-LLM secenegi yalnizca imaji varsa
        # sunulur (services/inference_engines.py).
        meta["inference_images"] = await self._present_images(
            {
                settings.inference_vllm_image,
                settings.inference_trtllm_image,
                settings.inference_llamacpp_image,
            }
        )

        memory_info = psutil.virtual_memory()
        return NodeInfo(
            hostname=hostname,
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            vram_total_mb=vram_total,
            cpu_cores=psutil.cpu_count(logical=True),
            ram_total_mb=int(memory_info.total / (1024 * 1024)),
            driver_version=driver_version,
            cuda_version=cuda_version,
            meta=meta,
        )

    # --- Calistirma --------------------------------------------------------

    async def launch(self, spec: RunSpec) -> LaunchResult:
        if spec.image_ref not in allowed_images():
            raise PermissionError(
                f"Image allowlist'te degil: {spec.image_ref}. "
                "Yalnizca repoda versiyonlanmis sablon image'lari calistirilabilir."
            )

        client = self._docker()
        image_labels = await self._require_local_image(client, spec.image_ref)
        # Acik cikarim oturumu varsa bu isin bellek tavani; yer yoksa burada durur.
        cuda_fraction = await reserved_cuda_fraction(spec, unified_memory=self._unified_memory)

        environment = {
            "RUN_ID": str(spec.run_id),
            "JOB_ID": str(spec.job_id),
            "MLFLOW_TRACKING_URI": settings.mlflow_tracking_uri,
            "MLFLOW_RUN_ID": spec.mlflow_run_id or "",
            # Olay bildirmeyen kosuda bos birakilir: Reporter bos
            # `api_url` gorunce hic istek ATMAZ (bkz. Reporter._send).
            "PLATFORM_API_URL": settings.platform_api_url if spec.reports_events else "",
            "PLATFORM_JOB_TOKEN": spec.job_token if spec.reports_events else "",
            "S3_ENDPOINT": settings.s3_endpoint,
            "S3_BUCKET": settings.s3_bucket_artifacts,
            "S3_BUCKET_DATASETS": settings.s3_bucket_datasets,
            "S3_BUCKET_EXPORTS": settings.s3_bucket_exports,
            "S3_BUCKET_CACHE": settings.s3_bucket_cache,
            "AWS_DEFAULT_REGION": settings.s3_region,
            # API'nin HF_HOME'u (/cache/hf) egitim konteynerinde BAGLI
            # DEGILDIR; yol burada, baglanan onbellege gore secilir.
            "HF_HOME": container_hf_home(),
            "WORKSPACE": CONTAINER_WORKSPACE,
            "PYTHONUNBUFFERED": "1",
            **job_resource_env(
                spec, unified_memory=self._unified_memory, cuda_fraction=cuda_fraction
            ),
            **spec.env,
            # Kimlik ve cevrimdisi kip spec.env'den SONRA yazilir: hicbir
            # cagiran ise root kimligi ya da ag erisimi geciremez.
            # Kimlik ise ozel ve gecicidir (services/scoped_credentials.py);
            # `scoped` kipte kimliksiz spec burada reddedilir.
            **scoped_credentials.process_environment(spec.s3_credentials),
            **egress.offline_environment(spec.allow_egress),
        }
        # P8: token yalnizca ihtiyaci olan ise (kapali/ozel model indiren ya da
        # Hub'a yayin yapan) verilir; yayin token'i yalnizca yayin isine.
        hf_token = await hf_token_for(spec.hf_access)
        if hf_token:
            environment["HF_TOKEN"] = hf_token

        # Mutlak yol hesabi bloklayici bir dosya sistemi cagrisidir; once yapilir.
        workspace_path = await asyncio.to_thread(os.path.abspath, spec.workspace_path)
        engine_cache = _engine_cache_mounts(spec, image_labels)
        models = await asyncio.to_thread(local_model_mounts)
        mounts = _workspace_mounts(workspace_path) + engine_cache + models
        if engine_cache:
            environment.update(ENGINE_CACHE_ENV)
        if _uses_subpath(mounts):
            self._require_subpath_support(client)

        device_requests = []
        if spec.gpu_required:
            import docker.types

            if spec.device_index is None:
                device_requests.append(docker.types.DeviceRequest(count=-1, capabilities=[["gpu"]]))
            else:
                # Konteyner yalnizca kendi kartini gorur (services/gpu_devices).
                device_id = await asyncio.to_thread(self._device_id, spec.device_index)
                device_requests.append(
                    docker.types.DeviceRequest(device_ids=[device_id], capabilities=[["gpu"]])
                )
                environment["MTP_GPU_DEVICE_INDEX"] = str(spec.device_index)

        extra: dict[str, Any] = {}

        # Ag (BUG-DEPLOY-17): `allow_egress` eskiden yalnizca bir etiketti.
        # Kapaliysa is `internal: true` agda kosar (yalnizca MinIO, MLflow,
        # API; internete cikis yok). Aciksa `egress` aginda (model indirme
        # icin cikis var; Postgres ve Redis YOK). Ag yoksa ya da kosullari
        # tutmuyorsa is BASLATILMAZ. Bellek kapisindan ONCE denetlenir:
        # dakikalarca bekleyip sonra agdan dusmek anlamsiz olurdu.
        if spec.allow_egress:
            network = settings.training_network
            await self._run_sync(egress.require_egress_network, client, network)
        else:
            network = settings.training_isolated_network
            await self._run_sync(egress.require_isolated_network, client, network)

        # Birlesik bellekte bos bellek yetmiyorsa baslatma (S6).
        seen_available = await wait_for_memory_headroom()

        # Host RAM siniri kapidan SONRA hesaplanir: kapi beklediyse bos bellek
        # o arada artmistir.
        available = None
        if settings.training_job_memory_limit_mb < 0:
            available = seen_available or await asyncio.to_thread(available_memory_mb)
        memory_limit, limit_source = job_memory_limit_mb(
            spec, unified_memory=self._unified_memory, available_mb=available
        )
        # 50 sn motor yukleyip OOMKilled olmak yerine nedeniyle hemen dur.
        assert_session_host_memory(spec, memory_limit, limit_source, available)
        if memory_limit is not None:
            # Swap dahil ayni sinir: asim takasla uzamaz, OOMKilled olur.
            extra["mem_limit"] = f"{memory_limit}m"
            extra["memswap_limit"] = f"{memory_limit}m"
            # Betik sinirini is gunlugune yazar (common/memory_guard.py).
            environment["MTP_HOST_MEMORY_LIMIT_MB"] = str(memory_limit)

        # `containers.run` imaj yerelde yoksa kayit defterinden CEKER.
        # `create` cekmez: imaj yoksa ImageNotFound atar.
        container = await self._run_sync(
            client.containers.create,
            spec.image_ref,
            command=spec.entrypoint,
            detach=True,
            environment=environment,
            mounts=mounts,
            working_dir=CONTAINER_WORKSPACE,
            device_requests=device_requests or None,
            network=network,
            labels={
                "akort.job_id": str(spec.job_id),
                "akort.run_id": str(spec.run_id),
                "akort.template": spec.template_key,
                "akort.egress": "allow" if spec.allow_egress else "deny",
                "akort.memory_limit_mb": str(memory_limit or 0),
            },
            name=f"akort-run-{spec.run_id}",
            auto_remove=False,
            log_config=job_log_config(),
            **job_container_hardening(),
            **extra,
        )
        try:
            await self._run_sync(container.start)
        except Exception:
            # Baslatilamayan konteyner ad cakismasi birakmasin.
            await self._run_sync(container.remove, force=True)
            raise
        log.info(
            "local_docker.launched",
            container_id=container.id[:12],
            image=spec.image_ref,
            gpu=spec.gpu_required,
            egress=spec.allow_egress,
            network=network,
            s3_identity="scoped" if spec.s3_credentials is not None else "root",
            workspace_mode="volume-subpath" if _uses_subpath(mounts) else "bind",
            memory_limit_mb=memory_limit,
            memory_limit_source=limit_source,
            available_mb=available,
        )
        return LaunchResult(container_id=container.id, started=True)

    async def _present_images(self, image_refs: set[str]) -> list[str]:
        """Yerelde bulunan imajlar. Docker'a ulasilamazsa bos (varsayim yok)."""
        import docker.errors

        try:
            client = self._docker()
        except Exception as exc:  # Docker soketi yoksa dugum yine bildirilir
            log.warning("local_docker.images_unavailable", error=str(exc)[:200])
            return []
        present: list[str] = []
        for image_ref in sorted(image_refs):
            try:
                await self._run_sync(client.images.get, image_ref)
            except docker.errors.ImageNotFound:
                continue
            except Exception as exc:
                log.warning(
                    "local_docker.image_check_failed", image=image_ref, error=str(exc)[:200]
                )
                continue
            present.append(image_ref)
        return present

    async def _require_local_image(self, client: Any, image_ref: str) -> dict[str, str]:
        """Imaj yerelde olmali; CEKILMEZ. Doner: imajin etiketleri."""
        import docker.errors

        try:
            image = await self._run_sync(client.images.get, image_ref)
        except docker.errors.ImageNotFound as exc:
            raise RuntimeError(
                f"Imaj bu makinede yok: {image_ref}. Egitim imajlari cekilmez, derlenir: "
                "make build-training-all build-export (DGX Spark: make build-training-spark)."
            ) from exc
        attrs = getattr(image, "attrs", None) or {}
        return dict((attrs.get("Config") or {}).get("Labels") or {})

    def _require_subpath_support(self, client: Any) -> None:
        """Named volume alt dizini icin daemon en az API 1.45 olmali."""
        raw = getattr(getattr(client, "api", None), "api_version", None)
        version = _api_version_tuple(raw)
        if version is None or version < MIN_SUBPATH_API_VERSION:
            wanted = ".".join(map(str, MIN_SUBPATH_API_VERSION))
            raise RuntimeError(
                f"Docker API {raw or 'bilinmiyor'}: named volume alt dizini (subpath) "
                f"en az API {wanted} (Docker Engine 26) ister. Docker'i guncelleyin ya da "
                "is dizinini host dizinine alin (infra/docker-compose.datadir.yml)."
            )

    async def image_fingerprint(self, image_ref: str) -> dict[str, Any]:
        """Docker'a imajin icerik kimligini sorar.

        Iki ayri kimlik vardir ve ikisi de yazilir:

        - `image_id`: imaj yapilandirmasinin sha256'si. Yerel olarak
          derlenmis imajlarda da vardir; bu depodaki sablon imajlari
          bir kayit defterine itilmedigi icin ELDEKI tek degismez kimlik
          genellikle budur.
        - `repo_digest`: kayit defterindeki digest. Yalnizca imaj
          itilmis/cekilmisse bulunur.
        """
        try:
            client = self._docker()
            image = await self._run_sync(client.images.get, image_ref)
        except Exception as exc:
            return {
                "ref": image_ref,
                "resolved": False,
                "reason": f"{type(exc).__name__}: {exc}"[:200],
            }
        attrs = getattr(image, "attrs", {}) or {}
        digests = attrs.get("RepoDigests") or []
        labels = (attrs.get("Config") or {}).get("Labels") or {}
        revision = build_info.parse_revision(labels.get(build_info.REVISION_LABEL))
        return {
            "ref": image_ref,
            "resolved": True,
            "image_id": getattr(image, "id", None),
            "repo_digest": digests[0] if digests else None,
            "created": attrs.get("Created"),
            # Imajin derlendigi commit (scripts/git_revision.sh).
            "revision": revision["commit"],
            "revision_dirty": revision["dirty"],
        }

    async def stream_logs(self, container_id: str) -> AsyncIterator[str]:
        client = self._docker()
        container = await self._run_sync(client.containers.get, container_id)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=1000)

        def _put(item: str | None) -> None:
            asyncio.run_coroutine_threadsafe(queue.put(item), loop).result()

        def _pump() -> None:
            recent: deque[str] = deque(maxlen=LOG_DEDUPE_LINES)
            since: float | None = None
            try:
                while True:
                    skipping = since is not None
                    seen = set(recent)
                    last_line_at = time.time()
                    extra = {"since": since} if since is not None else {}
                    assembler = LineAssembler()
                    try:
                        stream = container.logs(
                            stream=True, follow=True, stdout=True, stderr=True, **extra
                        )
                        for chunk in stream:
                            for line in assembler.feed(chunk):
                                last_line_at = time.time()
                                # Yeniden baglanmada ortusen bastaki satirlar atlanir.
                                if skipping and line in seen:
                                    continue
                                skipping = False
                                recent.append(line)
                                _put(line)
                        for line in assembler.close():
                            recent.append(line)
                            _put(line)
                    except Exception as exc:  # vekil/ag kesintisi: konteynere bakilir
                        log.info(
                            "local_docker.log_stream_broken",
                            container_id=container_id[:12],
                            error=type(exc).__name__,
                        )
                    if not _still_running(container):
                        return
                    since = max(0.0, last_line_at - LOG_RECONNECT_OVERLAP_SECONDS)
                    log.info("local_docker.log_stream_reconnect", container_id=container_id[:12])
                    time.sleep(LOG_RECONNECT_PAUSE_SECONDS)
            finally:
                _put(None)

        task = asyncio.create_task(asyncio.to_thread(_pump))
        try:
            while True:
                line = await queue.get()
                if line is None:
                    break
                yield line
        finally:
            task.cancel()

    async def wait(self, container_id: str) -> RunOutcome:
        client = self._docker()
        container = await self._run_sync(client.containers.get, container_id)
        result = await self._wait_exit(container, container_id)
        exit_code = int(result.get("StatusCode", 1))

        # OOM'u exit code disinda Docker'in kendi bayragindan da tespit et.
        # `OOMKilled` host RAM'idir (cgroup siniri ya da host'un OOM'u);
        # CUDA OOM'unu betik yakalar ve 2 ile cikar.
        await self._run_sync(container.reload)
        state = container.attrs.get("State", {})
        detail: dict[str, Any] = {
            "state": {k: state.get(k) for k in ("OOMKilled", "Error", "FinishedAt")}
        }
        grace_seconds = self._cancel_grace.pop(container_id, None)
        if state.get("OOMKilled"):
            exit_code = 2
            limit_bytes = int((container.attrs.get("HostConfig") or {}).get("Memory") or 0)
            detail["host_oom"] = True
            detail["memory_limit_mb"] = limit_bytes // (1024 * 1024) or None
        elif grace_seconds is not None:
            cancelled = cancelled_outcome(exit_code, grace_seconds=grace_seconds, detail=detail)
            if cancelled is not None:
                return cancelled

        error_code, message = EXIT_CODE_TO_ERROR.get(exit_code, (None, None))
        return RunOutcome(
            exit_code=exit_code,
            error_code=error_code,
            error_message=message,
            detail=detail,
        )

    async def _wait_exit(self, container: Any, container_id: str) -> dict[str, Any]:
        """Konteyner bitene kadar bekler; kopan ya da zaman asimina giren istek yenilenir.

        Tek, sinirsiz bir `wait` istegi vekilin bosta kalma sinirinda kesiliyordu.
        Istek `WAIT_POLL_SECONDS`'te bir yenilenir; kopma da (or. ChunkedEncodingError)
        ayni sekilde ele alinir: konteyner bittiyse cikis kodu durumdan okunur.
        """
        while True:
            try:
                return dict(await self._run_sync(container.wait, timeout=WAIT_POLL_SECONDS))
            except Exception as exc:
                import requests

                if not isinstance(exc, requests.exceptions.RequestException):
                    raise
                if not await self._run_sync(_still_running, container):
                    state = container.attrs.get("State", {})
                    return {"StatusCode": state.get("ExitCode", 1)}
                if not isinstance(exc, requests.exceptions.ReadTimeout):
                    log.info(
                        "local_docker.wait_reconnect",
                        container_id=container_id[:12],
                        error=type(exc).__name__,
                    )

    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:
        client = self._docker()
        container = await self._run_sync(client.containers.get, container_id)
        log.info("local_docker.sigterm", container_id=container_id[:12])
        self._cancel_grace[container_id] = grace_seconds
        # Docker `stop`, once SIGTERM gonderir, timeout sonunda SIGKILL eder.
        await self._run_sync(container.stop, timeout=grace_seconds)

    async def cleanup(self, container_id: str) -> None:
        client = self._docker()
        try:
            container = await self._run_sync(client.containers.get, container_id)
            await self._run_sync(container.remove, force=True)
        except Exception as exc:
            log.warning("local_docker.cleanup_failed", error=str(exc))

    # --- Gozetim -------------------------------------------------------------

    async def list_workloads(self) -> list[Workload]:
        """Platformun baslattigi (etiketli) butun konteynerler, duranlar dahil."""
        client = self._docker()
        containers = await self._run_sync(
            client.containers.list, all=True, filters={"label": "akort.run_id"}
        )
        return [_workload(container) for container in containers]

    async def tail_logs(self, handle: str, *, lines: int = 200) -> str:
        import docker.errors

        client = self._docker()
        try:
            container = await self._run_sync(client.containers.get, handle)
            raw = await self._run_sync(container.logs, tail=lines)
        except docker.errors.NotFound:
            return ""
        return bytes(raw).decode("utf-8", "replace")

    async def terminate(self, handle: str, *, grace_seconds: int) -> None:
        """Konteyneri durdurur ve siler; yoksa sessizce gecer (baska bir
        gozetimci once davranmis olabilir)."""
        import docker.errors

        client = self._docker()
        try:
            container = await self._run_sync(client.containers.get, handle)
        except docker.errors.NotFound:
            return
        log.warning("local_docker.terminate", container_id=handle[:12], grace=grace_seconds)
        try:
            await self._run_sync(container.stop, timeout=grace_seconds)
            await self._run_sync(container.remove, force=True)
        except docker.errors.NotFound:
            return

    # --- Telemetri ---------------------------------------------------------

    async def sample_job_memory(self, container_id: str) -> int | None:
        try:
            container = await self._run_sync(self._docker().containers.get, container_id)
            stats = await self._run_sync(container.stats, stream=False, one_shot=True)
        except Exception as exc:  # konteyner bitti ya da daemon yanit vermedi
            log.debug("local_docker.memory_sample_failed", error=str(exc))
            return None
        return job_memory_mb(stats)

    def _nvml(self) -> Any | None:
        try:
            import pynvml
        except ImportError:
            return None
        if not self._nvml_ready:
            try:
                pynvml.nvmlInit()
                self._nvml_ready = True
            except Exception as exc:  # pragma: no cover - surucuye bagli
                log.warning("local_docker.nvml_init_failed", error=str(exc))
                return None
        return pynvml

    def _device_id(self, index: int) -> str:
        """Docker'a verilecek kart kimligi: UUID (kalici), okunamazsa dizin."""
        nvml = self._nvml()
        if nvml is not None:
            try:
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
                value = nvml.nvmlDeviceGetUUID(handle)
                text = value.decode() if isinstance(value, bytes) else str(value)
                if text:
                    return text
            except Exception as exc:  # pragma: no cover - surucuye bagli
                log.warning("local_docker.gpu_uuid_unreadable", index=index, error=str(exc))
        return str(index)

    async def sample_gpu(self, device_index: int | None = None) -> GpuSample | None:
        """GERCEK olcum. Bellek okunamiyorsa None (uydurma deger uretilmez).

        Birlesik bellekte (GB10) NVML bellek sorgusu desteklenmez; bellek
        sistem havuzundan okunur (bkz. services/nvml_telemetry.py). Kullanim,
        sicaklik ve guc bellekten BAGIMSIZ raporlanir. `device_index`: isin
        karti (bos = 0. kart).
        """
        nvml = self._nvml()
        if nvml is None:
            return None
        try:
            device = await asyncio.to_thread(nvml_telemetry.read_device, nvml, device_index or 0)
        except Exception as exc:  # pragma: no cover - surucuye bagli
            log.warning("local_docker.gpu_sample_failed", error=str(exc))
            return None
        if device.memory_total_mb is None or device.memory_used_mb is None:
            return None
        return GpuSample(
            vram_used_mb=device.memory_used_mb,
            vram_total_mb=device.memory_total_mb,
            # Okunamayan kullanim None kalir; 0.0 yazmak uydurma metrik olur.
            utilization_percent=device.utilization_percent,
            temperature_c=device.temperature_c,
            power_watts=device.power_watts,
            throttling=device.throttling,
            memory_source=device.memory_source,
        )


def _docker_time(value: str | None) -> datetime | None:
    """Docker'in RFC 3339 zamani (nanosaniyeli); bos ya da sifir deger None."""
    if not value or value.startswith("0001-"):
        return None
    # Python nanosaniyeyi okumaz; saniyenin kesri gozetim icin gereksiz.
    trimmed = re.sub(r"\.\d+", "", value).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(trimmed)
    except ValueError:
        return None


def _workload(container: Any) -> Workload:
    labels = container.labels or {}
    state = (container.attrs or {}).get("State", {})
    started = _docker_time(state.get("StartedAt")) or _docker_time(
        (container.attrs or {}).get("Created")
    )
    return Workload(
        handle=container.id,
        job_id=labels.get("akort.job_id"),
        run_id=labels.get("akort.run_id"),
        template_key=labels.get("akort.template"),
        running=container.status in {"running", "restarting", "paused", "created"},
        started_at=started,
        oom_killed=bool(state.get("OOMKilled")),
        memory_limit_mb=_int_label(labels.get("akort.memory_limit_mb")),
    )


def _int_label(value: Any) -> int | None:
    try:
        number = int(str(value))
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None
