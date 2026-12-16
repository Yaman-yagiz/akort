"""Donanim profilleri ve hesaplama arka uclari.

Platform TEK bir hizlandirici uzerinde calisir ama BELIRLI bir karta bagli
degildir. Etkin donanim su sirayla cozulur (bkz. `resolve_active_profile`):

  1. Kullanicinin istekteki acik secimi
  2. Makinede OLCULEN donanim: host ajani; ajan yoksa GPU worker'inin NVML
     olcumu (`host_metrics.worker_measured_profile`)
  3. Olcum yoksa kurulumun profili (`DEFAULT_HARDWARE_PROFILE`; Spark katmani
     GB10 profilini verir)
  4. Hicbiri yoksa acikca "varsayim" olarak isaretlenen yedek profil

Son adim bir OLCUM DEGILDIR ve oyle sunulmaz: kapasite yanitinda
kaynagi `fallback` olarak gorunur. Uydurulmus bir donanimi olculmus gibi
gostermek, bu platformun kacindigi seyin ta kendisidir.

Kapasite hesabi her donanim icin yapilabilir: ayrik NVIDIA GPU, Apple
Silicon birlesik bellek, ROCm veya yalnizca CPU.

Her arka ucun YETENEKLERI farklidir ve bu fark gercektir:
  - bitsandbytes 4-bit/8-bit pratikte yalnizca CUDA'da calisir; Apple
    Silicon'da QLoRA YOKTUR.
  - Apple Silicon'da bellek CPU ile paylasilir (unified); kullanilabilir pay
    isletim sistemi tarafindan sinirlanir.
  - Docker macOS'ta GPU'ya erisemez; MPS ancak host process runner ile
    kullanilabilir (bkz. `app/compute/local_process.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ComputeBackend(StrEnum):
    CUDA = "cuda"
    MPS = "mps"
    ROCM = "rocm"
    CPU = "cpu"


class HardwareClass(StrEnum):
    DISCRETE_GPU = "discrete-gpu"
    UNIFIED_MEMORY = "unified-memory"
    CPU_ONLY = "cpu-only"


@dataclass(frozen=True, slots=True)
class ProfileNote:
    """Donanim profiline ya da arka uca ait tek bir not.

    `text` ASCII Turkce cumledir: API istemcileri ve eski arayuz icin yedek
    olarak `notes` listesinde aynen yayinlanir. Arayuz cumleyi `code` ve
    `detail`'deki sayilardan kendi dilinde kurar (`note_items`).
    """

    code: str
    text: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.text, "detail": dict(self.detail)}


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """Bir hesaplama arka ucunun gercek yetenekleri."""

    bitsandbytes: bool
    """4-bit/8-bit bnb quantization (QLoRA) destegi."""

    paged_optimizers: bool
    """paged_adamw_8bit gibi sayfalanmis optimizer'lar."""

    flash_attention: bool
    bf16: bool
    fp16: bool
    fp8: bool
    gradient_checkpointing: bool
    torch_compile: bool
    mlx: bool
    """Apple MLX cercevesi (yalnizca Apple Silicon)."""

    llama_cpp: bool
    """GGUF ile yerel inference."""

    vllm: bool
    container_gpu_passthrough: bool
    """Docker konteynerine GPU aktarilabilir mi."""

    notes: tuple[ProfileNote, ...] = field(default=())


CAPABILITIES: dict[ComputeBackend, BackendCapabilities] = {
    ComputeBackend.CUDA: BackendCapabilities(
        bitsandbytes=True,
        paged_optimizers=True,
        flash_attention=True,
        bf16=True,
        fp16=True,
        fp8=False,  # Ada donanimda destekler; egitim yiginlarinda kararli degil
        gradient_checkpointing=True,
        torch_compile=True,
        mlx=False,
        llama_cpp=True,
        vllm=True,
        container_gpu_passthrough=True,
    ),
    ComputeBackend.MPS: BackendCapabilities(
        bitsandbytes=False,
        paged_optimizers=False,
        flash_attention=False,
        bf16=True,
        fp16=True,
        fp8=False,
        gradient_checkpointing=True,
        torch_compile=False,
        mlx=True,
        llama_cpp=True,
        vllm=False,
        container_gpu_passthrough=False,
        notes=(
            ProfileNote(
                "mps_no_bitsandbytes",
                "bitsandbytes CUDA'ya baglidir; Apple Silicon'da 4-bit/8-bit QLoRA "
                "kullanilamaz. Kucuk modeller bf16 LoRA ile egitilebilir.",
            ),
            ProfileNote(
                "mps_no_docker_gpu",
                "Docker macOS'ta GPU'ya erisemez; egitim host process runner ile calisir.",
            ),
            ProfileNote(
                "mps_shared_memory",
                "Bellek CPU ile paylasilir; buyuk modellerde sistem takas yapmaya "
                "baslar ve hiz ciddi duser.",
            ),
        ),
    ),
    ComputeBackend.ROCM: BackendCapabilities(
        bitsandbytes=False,
        paged_optimizers=False,
        flash_attention=True,
        bf16=True,
        fp16=True,
        fp8=False,
        gradient_checkpointing=True,
        torch_compile=True,
        mlx=False,
        llama_cpp=True,
        vllm=True,
        container_gpu_passthrough=True,
        notes=(
            ProfileNote(
                "rocm_unverified",
                "ROCm destegi bu surumde dogrulanmadi; kapasite hesabi bilgi amaclidir.",
            ),
        ),
    ),
    ComputeBackend.CPU: BackendCapabilities(
        bitsandbytes=False,
        paged_optimizers=False,
        flash_attention=False,
        bf16=True,
        fp16=False,
        fp8=False,
        gradient_checkpointing=True,
        torch_compile=False,
        mlx=False,
        llama_cpp=True,
        vllm=False,
        container_gpu_passthrough=True,
        notes=(
            ProfileNote(
                "cpu_slow",
                "CPU egitimi yalnizca cok kucuk modeller ve dogrulama amaclidir; "
                "GPU'ya gore 20-100 kat yavastir.",
                {"slowdown_min": 20, "slowdown_max": 100},
            ),
        ),
    ),
}


# Modele ayrilabilecek bellek orani - TEK kaynak (M6). Donanim sayfasi
# (profil) ve egitim on-ucusu (olculen dugum) ayni orani kullanir; eskiden
# on-ucus ayrik GPU'da belleğin %100'unu, kapasite hesabi %94'unu sayiyordu
# ve ayni is bir ekranda "sigar", digerinde "sigmaz" gorunebiliyordu.
#
# Ayrik GPU: surucu ve goruntuleme payi dusulur.
DISCRETE_USABLE_FRACTION = 0.94
# Birlesik bellek (Apple Silicon, NVIDIA GB10): isletim sistemi ve CPU ayni
# havuzu kullanir. Apple'in `iogpu.wired_limit_pct` varsayilani ~%75'tir;
# GB10 icin ayni varsayim kullanilir ve makinede olculmelidir.
UNIFIED_USABLE_FRACTION = 0.75


def usable_fraction(*, unified_memory: bool) -> float:
    return UNIFIED_USABLE_FRACTION if unified_memory else DISCRETE_USABLE_FRACTION


def usable_memory_mb(total_mb: int, *, unified_memory: bool) -> int:
    """Olculen toplam bellekten model + aktivasyon icin kullanilabilir pay."""
    return int(total_mb * usable_fraction(unified_memory=unified_memory))


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Kapasite hesabinin yapilacagi donanim."""

    key: str
    name: str
    backend: ComputeBackend
    hardware_class: HardwareClass

    accelerator_memory_mb: int
    """Ayrik GPU'da VRAM; birlesik bellekte toplam sistem bellegi."""

    system_ram_mb: int | None
    """Makinenin RAM'i. Katalogdaki ayrik kart profillerinde None: kartin
    katalogu takildigi makinenin RAM'ini bilemez (eskiden her karta 32 GB
    yaziliyordu ve Donanim sayfasi bunu makinenin degeri gibi gosteriyordu)."""
    cpu_cores: int | None

    unified_memory: bool = False
    usable_memory_fraction: float = DISCRETE_USABLE_FRACTION
    """Modele ayrilabilecek bellek orani.

    Ayrik GPU'da surucu ve goruntuleme payi; birlesik bellekte isletim
    sisteminin payi cikarilir (Apple'in `iogpu.wired_limit_pct` varsayilani
    yaklasik %75'tir).
    """

    compute_capability: str | None = None
    memory_bandwidth_gbps: float | None = None

    tdp_watts: int | None = None
    """Ureticinin BILDIRDIGI tepe guc tuketimi - olcum DEGILDIR.

    Yalnizca yap/satin al hesabinda "bu kartla ayda ne kadar elektrik"
    sorusu icin kullanilir; gercek bir kosunun enerjisi telemetriden
    integre edilir (bkz. `services/resources.py`). Apple SoC'lerde uretici
    boyle bir deger yayinlamaz, bu yuzden None birakilir ve uydurulmaz.
    """

    vendor: str = ""
    notes: tuple[ProfileNote, ...] = field(default=())
    is_fallback: bool = False
    """Donanim OLCULEMEDIGINDE kullanilan yedek profil mi.

    Bu bir "hedef donanim" isareti DEGILDIR. Platformun sabit bir
    referans karti yoktur; bu bayrak yalnizca "olcum yoksa hesabi neyin
    uzerinden yaptik" sorusunu yanitlar ve yanitta gorunur kalir.
    """

    @property
    def capabilities(self) -> BackendCapabilities:
        return CAPABILITIES[self.backend]

    @property
    def usable_memory_mb(self) -> int:
        """Model + aktivasyon icin gercekten kullanilabilir bellek."""
        return int(self.accelerator_memory_mb * self.usable_memory_fraction)

    def to_dict(self) -> dict[str, Any]:
        caps = self.capabilities
        return {
            "key": self.key,
            "name": self.name,
            "backend": str(self.backend),
            "hardware_class": str(self.hardware_class),
            "accelerator_memory_mb": self.accelerator_memory_mb,
            "usable_memory_mb": self.usable_memory_mb,
            "system_ram_mb": self.system_ram_mb,
            "cpu_cores": self.cpu_cores,
            "unified_memory": self.unified_memory,
            "usable_memory_fraction": self.usable_memory_fraction,
            "compute_capability": self.compute_capability,
            "memory_bandwidth_gbps": self.memory_bandwidth_gbps,
            "tdp_watts": self.tdp_watts,
            "vendor": self.vendor,
            "is_fallback": self.is_fallback,
            # `notes` eski bicim (yalnizca metin); `note_items` ayni notlari
            # ayni sirayla kod + sayilarla tasir.
            "notes": [note.text for note in (*self.notes, *caps.notes)],
            "note_items": [note.to_dict() for note in (*self.notes, *caps.notes)],
            "capabilities": {
                "bitsandbytes": caps.bitsandbytes,
                "paged_optimizers": caps.paged_optimizers,
                "flash_attention": caps.flash_attention,
                "bf16": caps.bf16,
                "fp16": caps.fp16,
                "fp8": caps.fp8,
                "gradient_checkpointing": caps.gradient_checkpointing,
                "torch_compile": caps.torch_compile,
                "mlx": caps.mlx,
                "llama_cpp": caps.llama_cpp,
                "vllm": caps.vllm,
                "container_gpu_passthrough": caps.container_gpu_passthrough,
            },
        }


def _nvidia(
    key: str,
    name: str,
    vram_gb: int,
    *,
    capability: str,
    bandwidth: float | None,
    tdp: int | None = None,
) -> HardwareProfile:
    return HardwareProfile(
        key=key,
        name=name,
        backend=ComputeBackend.CUDA,
        hardware_class=HardwareClass.DISCRETE_GPU,
        accelerator_memory_mb=vram_gb * 1024,
        # Ayrik kartin profili makineyi tanimlamaz: RAM ve cekirdek bilinmez.
        system_ram_mb=None,
        cpu_cores=None,
        usable_memory_fraction=DISCRETE_USABLE_FRACTION,
        compute_capability=capability,
        memory_bandwidth_gbps=bandwidth,
        tdp_watts=tdp,
        vendor="NVIDIA",
    )


def _apple(
    key: str, name: str, memory_gb: int, cores: int, *, bandwidth: float | None
) -> HardwareProfile:
    # Bant genisligi olculmemisse uydurulmaz (Bolum 0.2). Profil bunun yerine
    # nedeni tasir; hesaplayici token/s tahminini bastirir.
    notes: tuple[ProfileNote, ...] = ()
    if bandwidth is None:
        notes = (
            ProfileNote(
                "bandwidth_unmeasured",
                "Bellek bant genisligi olculmemis; token/s tahmini verilmez. "
                "`make agent-once` ile kendi makinenizde olcebilirsiniz.",
            ),
        )
    return HardwareProfile(
        key=key,
        name=name,
        backend=ComputeBackend.MPS,
        hardware_class=HardwareClass.UNIFIED_MEMORY,
        accelerator_memory_mb=memory_gb * 1024,
        system_ram_mb=memory_gb * 1024,
        cpu_cores=cores,
        unified_memory=True,
        # Apple varsayilani: GPU'ya ayrilabilen wired bellek ~%75.
        usable_memory_fraction=UNIFIED_USABLE_FRACTION,
        memory_bandwidth_gbps=bandwidth,
        vendor="Apple",
        notes=notes,
    )


# Olcum yapilamadiginda kullanilan yedek. Belirli bir urun DEGILDIR:
# 8 GB, tuketici sinifi bir CUDA kartinin muhafazakar yaklasimidir ve
# yanitta `is_fallback` ile isaretlenir. Bir kullanicinin karti daha
# buyukse hesap onu kisitlar - fazla soz vermektense az soz vermek.
FALLBACK_PROFILE = HardwareProfile(
    key="fallback-8gb",
    name="Olculemeyen donanim (varsayim: 8 GB)",
    backend=ComputeBackend.CUDA,
    hardware_class=HardwareClass.DISCRETE_GPU,
    accelerator_memory_mb=8 * 1024,
    system_ram_mb=16 * 1024,
    cpu_cores=8,
    usable_memory_fraction=DISCRETE_USABLE_FRACTION,
    vendor="",
    notes=(
        ProfileNote(
            "fallback_assumed",
            "Donanim olculemedi; bu profil bir VARSAYIMDIR. Gercek degerler "
            "icin `make agent` ile host ajanini calistirin ya da Donanim "
            "sayfasindan profil secin.",
            {"assumed_memory_gb": 8},
        ),
    ),
    is_fallback=True,
)


PROFILES: list[HardwareProfile] = [
    FALLBACK_PROFILE,
    # --- Yaygin NVIDIA kartlari --------------------------------------------
    _nvidia(
        "rtx-4060-8gb",
        "NVIDIA GeForce RTX 4060 (8 GB)",
        8,
        capability="8.9",
        bandwidth=272.0,
        tdp=115,
    ),
    _nvidia(
        "rtx-3060-12gb",
        "NVIDIA GeForce RTX 3060 (12 GB)",
        12,
        capability="8.6",
        bandwidth=360.0,
        tdp=170,
    ),
    _nvidia(
        "rtx-4070-12gb",
        "NVIDIA GeForce RTX 4070 (12 GB)",
        12,
        capability="8.9",
        bandwidth=504.0,
        tdp=200,
    ),
    _nvidia(
        "rtx-4080-16gb",
        "NVIDIA GeForce RTX 4080 (16 GB)",
        16,
        capability="8.9",
        bandwidth=717.0,
        tdp=320,
    ),
    _nvidia(
        "rtx-4090-24gb",
        "NVIDIA GeForce RTX 4090 (24 GB)",
        24,
        capability="8.9",
        bandwidth=1008.0,
        tdp=450,
    ),
    _nvidia(
        "rtx-5090-32gb",
        "NVIDIA GeForce RTX 5090 (32 GB)",
        32,
        capability="12.0",
        bandwidth=1792.0,
        tdp=575,
    ),
    _nvidia("a100-40gb", "NVIDIA A100 (40 GB)", 40, capability="8.0", bandwidth=1555.0, tdp=250),
    # SXM5 surumu: 3,35 TB/s ve 700 W. Eskiden SXM bant genisligi PCIe TDP'siyle
    # (350 W) birlikte yaziliyordu; iki farkli kart karismisti.
    _nvidia(
        "h100-80gb", "NVIDIA H100 SXM (80 GB)", 80, capability="9.0", bandwidth=3350.0, tdp=700
    ),
    # --- NVIDIA birlesik bellek (Grace Blackwell) ---------------------------
    # DGX Spark, ayrik GPU'lardan iki bakimdan ayrilir: bellek CPU ile
    # PAYLASILIR (LPDDR5X) ve CPU aarch64'tur. Birincisi kapasite hesabini
    # etkiler ve burada modellenir. Ikincisi EGITIM IMAJLARINI etkiler:
    # varsayilan taban (`pytorch/pytorch`) yalnizca linux/amd64'tur; Spark'ta
    # imajlar NGC tabaniyla derlenir (`make build-training-spark`,
    # docs/hardware/dgx-spark.tr.md).
    #
    # Bellek: urun 128 GB'tir; isletim sisteminin gordugu toplam (MemTotal)
    # DGX OS 7.6'da 124.542 MiB'tir (121,6 GiB; 2026-10-15 olculdu, eski
    # cekirdekte ~119,7 GiB). Gercek deger worker NVML yedegi (MemTotal) ya da
    # host ajani ile OLCULUR; bu profil yalnizca olcum yokken kullanilir.
    HardwareProfile(
        key="dgx-spark-gb10-128gb",
        name="NVIDIA DGX Spark — GB10 (128 GB birlesik)",
        backend=ComputeBackend.CUDA,
        hardware_class=HardwareClass.UNIFIED_MEMORY,
        accelerator_memory_mb=124_542,
        system_ram_mb=124_542,
        cpu_cores=20,
        unified_memory=True,
        # Birlesik bellekte isletim sistemi ve CPU ayni havuzu kullanir.
        # Apple profillerindeki oranla ayni varsayim kullanilir; gercek
        # deger makinede olculmelidir.
        usable_memory_fraction=UNIFIED_USABLE_FRACTION,
        compute_capability="12.1",
        # Ureticinin bildirdigi LPDDR5X bant genisligi. Ayrik GPU'lardaki
        # GDDR/HBM ile ayni verimi vermez; hiz tahmini iyimser olabilir.
        memory_bandwidth_gbps=273.0,
        # Ureticinin bildirdigi SISTEM guc butcesi (kart degil, kutu).
        tdp_watts=240,
        vendor="NVIDIA",
        notes=(
            ProfileNote(
                "spark_unified_memory",
                "Birlesik bellek: 128 GB CPU ve GPU arasinda paylasilir (isletim "
                "sisteminin gordugu ~121,6 GiB); kullanilabilir pay olculmemis bir "
                "varsayimdir.",
                {"total_gb": 128, "visible_gib": 121.6},
            ),
            ProfileNote(
                "spark_arm64_images",
                "CPU aarch64'tur. Varsayilan egitim imajlari linux/amd64'tur; bu "
                "makinede NGC tabanli arm64 imajlari gerekir: make build-training-spark.",
            ),
            ProfileNote(
                "spark_host_lockup",
                "Bellek tasmasi Python OOM'u yerine host kilitlenmesi olarak "
                "gelebilir; TRAINING_CUDA_MEMORY_FRACTION ile surec basina tavan "
                "konur (docs/hardware/dgx-spark.tr.md).",
            ),
            ProfileNote(
                "spark_bandwidth_reported",
                "Bant genisligi ureticinin bildirdigi degerdir, olculmemistir. "
                "Kendi makinenizde olcmek icin: make agent-once",
            ),
        ),
    ),
    # --- Apple Silicon ------------------------------------------------------
    _apple("apple-m1-8gb", "Apple M1 (8 GB)", 8, 8, bandwidth=68.3),
    _apple("apple-m1-16gb", "Apple M1 (16 GB)", 16, 8, bandwidth=68.3),
    _apple("apple-m2-16gb", "Apple M2 (16 GB)", 16, 8, bandwidth=100.0),
    _apple("apple-m2-pro-32gb", "Apple M2 Pro (32 GB)", 32, 12, bandwidth=200.0),
    _apple("apple-m3-pro-36gb", "Apple M3 Pro (36 GB)", 36, 12, bandwidth=150.0),
    _apple("apple-m3-max-48gb", "Apple M3 Max (48 GB)", 48, 16, bandwidth=400.0),
    _apple("apple-m4-pro-48gb", "Apple M4 Pro (48 GB)", 48, 14, bandwidth=273.0),
    _apple("apple-m4-max-64gb", "Apple M4 Max (64 GB)", 64, 16, bandwidth=546.0),
    _apple("apple-m4-max-128gb", "Apple M4 Max (128 GB)", 128, 16, bandwidth=546.0),
    # M5 ailesi: dogrulanmis bant genisligi degerimiz yok; uydurmak yerine
    # None birakiyoruz. Host ajani olcumle calistirilirsa (make agent; olcum varsayilan acik)
    # gercek deger profile yazilir ve token/sn tahmini uretilir.
    _apple("apple-m5-24gb", "Apple M5 (24 GB)", 24, 10, bandwidth=None),
    _apple("apple-m5-pro-48gb", "Apple M5 Pro (48 GB)", 48, 14, bandwidth=None),
    _apple("apple-m5-max-64gb", "Apple M5 Max (64 GB)", 64, 16, bandwidth=None),
    _apple("apple-m5-max-128gb", "Apple M5 Max (128 GB)", 128, 16, bandwidth=None),
    # --- CPU ----------------------------------------------------------------
    HardwareProfile(
        key="cpu-16gb",
        name="Yalnizca CPU (16 GB RAM)",
        backend=ComputeBackend.CPU,
        hardware_class=HardwareClass.CPU_ONLY,
        accelerator_memory_mb=16 * 1024,
        system_ram_mb=16 * 1024,
        cpu_cores=8,
        usable_memory_fraction=0.70,
        vendor="Generic",
    ),
    HardwareProfile(
        key="cpu-32gb",
        name="Yalnizca CPU (32 GB RAM)",
        backend=ComputeBackend.CPU,
        hardware_class=HardwareClass.CPU_ONLY,
        accelerator_memory_mb=32 * 1024,
        system_ram_mb=32 * 1024,
        cpu_cores=16,
        usable_memory_fraction=0.70,
        vendor="Generic",
    ),
]

PROFILE_INDEX: dict[str, HardwareProfile] = {p.key: p for p in PROFILES}
# Olculen donanimi isteyen anahtar (arayuz `__detected__` gonderiyordu).
DETECTED_PROFILE_KEYS = frozenset({"detected", "__detected__"})

# Olculen hizlandirici adindan katalog profiline: NVML'in verdigi ad katalog
# adiyla birebir ayni degildir ("NVIDIA GB10" / "NVIDIA DGX Spark — GB10").
CATALOG_ALIASES: dict[str, str] = {
    "nvidia gb10": "dgx-spark-gb10-128gb",
    "nvidia h100 80gb hbm3": "h100-80gb",
    "nvidia a100-pcie-40gb": "a100-40gb",
}


def _normalized_name(name: str) -> str:
    text = name.split("(", 1)[0].lower().replace("geforce", " ").replace("—", " ")
    return " ".join(text.split())


def catalog_profile_for(name: str | None, memory_mb: int | None = None) -> HardwareProfile | None:
    """Olculen kartin katalogdaki karsiligi (uretici degerleri icin); yoksa None.

    Ad tutsa da bellek katalogdan %20'den fazla farkliysa (or. ayni adin 16 GB
    surumu) eslenmez: yanlis kartin bant genisligini yazmaktan iyidir.
    """
    if not name:
        return None
    normalized = _normalized_name(name)
    profile = PROFILE_INDEX.get(CATALOG_ALIASES.get(normalized, ""))
    if profile is None:
        profile = next(
            (p for p in PROFILES if not p.is_fallback and _normalized_name(p.name) == normalized),
            None,
        )
    if profile is None:
        return None
    if memory_mb and profile.accelerator_memory_mb:
        ratio = memory_mb / profile.accelerator_memory_mb
        if not 0.8 <= ratio <= 1.25:
            return None
    return profile


def get_profile(key: str) -> HardwareProfile | None:
    return PROFILE_INDEX.get(key)


async def active_accelerator_name() -> str | None:
    """Bu makinedeki hizlandiricinin adi. Olculemezse None.

    Uydurulmaz: olcum yoksa "bilinmiyor" demek, yanlis bir kart adi
    yazmaktan iyidir. Katalogdaki dogrulama kayitlari bu ada gore
    "senin GPU'nda mi dogrulandi" sorusuna yanit verir.
    """
    from app.core.config import settings

    configured = (settings.gpu_name or "").strip()
    if configured:
        return configured

    from app.services.host_metrics import collect_host_metrics

    metrics = await collect_host_metrics()
    if not metrics.is_trustworthy:
        # Ajan yokken GPU worker'inin NVML olcumu (host_metrics.worker_measured_profile).
        from app.services.host_metrics import worker_measured_profile

        worker = await worker_measured_profile()
        return str(worker["name"]) if worker else None
    for gpu in metrics.gpus or []:
        name = str(gpu.get("name") or "").strip()
        if name:
            return name
    return None


def verified_on_active_gpu(measured_on: str | None, active_gpu: str | None) -> bool:
    """ "Bu GPU'da dogrulandi" iddiasinin TEK tanimi.

    Katalogdaki `is_verified_on_this_gpu` sutunu yalnizca "bir olcum kaydi
    var" demektir; iddia, olcumun yapildigi donanim (`verified_gpu_model`)
    ile makinenin O ANKI hizlandiricisi karsilastirilarak kurulur. Liste,
    detay, suzme ve uyumluluk matrisi ayni kurali kullanir; biri saklanan
    bayragi okurken digeri hesaplarsa ayni model bir ekranda "dogrulandi",
    otekinde "dogrulanmadi" gorunur.
    """
    measured = (measured_on or "").strip()
    return bool(measured and active_gpu and measured == active_gpu.strip())


def fallback_profile() -> HardwareProfile:
    """Olcum yoksa kullanilan profil. Bir "hedef donanim" DEGILDIR."""
    return FALLBACK_PROFILE


async def resolve_active_profile(
    key: str | None = None,
) -> tuple[HardwareProfile, str]:
    """Etkin donanim profili ve KAYNAGI.

    Sira: acik secim -> olculen donanim -> yedek varsayim. Kaynak
    yanitta tasinir; "olculdu" ile "varsayildi" ayrimi kullanicidan
    saklanmaz.

    Platformun sabit bir referans karti YOKTUR. Eskiden RTX 4060
    varsayilan kabul ediliyordu ve baska bir makinede calisan kullanici,
    kendi kartinin degil bir baskasinin kapasitesini goruyordu.
    """
    from app.core.config import settings

    if key:
        chosen = get_profile(key)
        if chosen is not None:
            return chosen, "configured"

    from app.services.host_metrics import detected_profile

    detected = await detected_profile()
    if detected:
        source = str(detected.get("source") or "detected")
        matched = get_profile(str(detected.get("key") or ""))
        if matched is not None:
            return matched, source
        profile = measured_profile(detected)
        if profile is not None:
            return profile, source
        # Eksik olcumden profil UYDURULMAZ; kurulumun profiline ya da yedege dusulur.

    # Kurulumun profili OLCUM YOKKEN kullanilir (Spark katmani GB10 profilini
    # verir). Eskiden olcumun onune geciyordu: Spark'ta Donanim sayfasi profilin
    # 122.570 MiB'ini, on-ucus olculen 124.542 MiB'i kullaniyordu.
    configured = (settings.default_hardware_profile or "").strip()
    if configured:
        chosen = get_profile(configured)
        if chosen is not None:
            return chosen, "configured"

    return FALLBACK_PROFILE, "fallback"


def measured_profile(detected: dict[str, Any]) -> HardwareProfile | None:
    """Olcumden profil: bellek, cekirdek, RAM olculen; bant genisligi ve TDP
    olculmediyse katalogdaki ayni kartin URETICI degeri (ve bu not edilir).

    Eksik olcumden profil uydurulmaz: bellek yoksa None.
    """
    try:
        memory = int(detected["accelerator_memory_mb"])
    except (KeyError, TypeError, ValueError):
        return None
    if memory <= 0:
        return None
    name = str(detected.get("name") or "")
    spec = catalog_profile_for(name, memory)
    bandwidth = detected.get("memory_bandwidth_gbps")
    bandwidth_measured = bandwidth is not None
    if bandwidth is None and spec is not None:
        bandwidth = spec.memory_bandwidth_gbps
    try:
        backend = ComputeBackend(str(detected.get("backend") or "cpu"))
    except ValueError:
        return None
    return custom_profile(
        name=name or "Olculmus donanim",
        backend=backend,
        accelerator_memory_mb=memory,
        system_ram_mb=int(detected["system_ram_mb"]) if detected.get("system_ram_mb") else None,
        cpu_cores=int(detected["cpu_cores"]) if detected.get("cpu_cores") else None,
        unified_memory=bool(detected.get("unified_memory")),
        memory_bandwidth_gbps=bandwidth,
        # Olculen hesaplama yetenegi kaybolmasin (BUG-DEPLOY-15; or. GB10: 12.1).
        compute_capability=detected.get("compute_capability")
        or (spec.compute_capability if spec else None),
        tdp_watts=spec.tdp_watts if spec else None,
        spec_profile=spec,
        spec_fields=_spec_fields(spec, bandwidth_from_spec=not bandwidth_measured),
        measured=True,
    )


def _spec_fields(spec: HardwareProfile | None, *, bandwidth_from_spec: bool) -> tuple[str, ...]:
    """Olculmeyip katalogdaki kartin uretici degerinden gelen alanlar."""
    if spec is None:
        return ()
    fields: list[str] = []
    if bandwidth_from_spec and spec.memory_bandwidth_gbps is not None:
        fields.append("bandwidth")
    if spec.tdp_watts is not None:
        fields.append("tdp")
    return tuple(fields)


def custom_profile(
    *,
    name: str,
    backend: ComputeBackend,
    accelerator_memory_mb: int,
    system_ram_mb: int | None,
    cpu_cores: int | None,
    unified_memory: bool = False,
    memory_bandwidth_gbps: float | None = None,
    compute_capability: str | None = None,
    tdp_watts: int | None = None,
    spec_profile: HardwareProfile | None = None,
    spec_fields: tuple[str, ...] = (),
    measured: bool = False,
) -> HardwareProfile:
    """Elle tanimlanan ya da makinede olculen donanim.

    `measured`: degerler makinede olculdu (Donanim sayfasinda "Olculen"). Elle
    girilen ozel donanim olculmus diye etiketlenmez (eskiden etiketleniyordu).
    `spec_profile`: olculmeyen alanlarin (bant genisligi, TDP) alindigi katalog
    karti; not olarak yazilir.
    """
    hardware_class = (
        HardwareClass.UNIFIED_MEMORY
        if unified_memory
        else HardwareClass.CPU_ONLY
        if backend == ComputeBackend.CPU
        else HardwareClass.DISCRETE_GPU
    )
    return HardwareProfile(
        key="custom",
        name=name,
        backend=backend,
        hardware_class=hardware_class,
        accelerator_memory_mb=accelerator_memory_mb,
        system_ram_mb=system_ram_mb,
        cpu_cores=cpu_cores,
        unified_memory=unified_memory,
        usable_memory_fraction=usable_fraction(unified_memory=unified_memory),
        memory_bandwidth_gbps=memory_bandwidth_gbps,
        compute_capability=compute_capability,
        tdp_watts=tdp_watts,
        vendor="Olculmus" if measured else "Ozel",
        notes=_custom_notes(measured=measured, spec_profile=spec_profile, spec_fields=spec_fields),
    )


def _custom_notes(
    *, measured: bool, spec_profile: HardwareProfile | None, spec_fields: tuple[str, ...]
) -> tuple[ProfileNote, ...]:
    notes: list[ProfileNote] = []
    if measured:
        notes.append(
            ProfileNote("measured_profile", "Bu profil makinenizden OLCULEN degerlerden uretildi.")
        )
    else:
        notes.append(
            ProfileNote(
                "custom_profile",
                "Bu profil elle girilen degerlerden uretildi; makinede olculmedi.",
            )
        )
    if spec_profile is not None and spec_fields:
        labels = {"bandwidth": "bant genisligi", "tdp": "TDP"}
        fields = " ve ".join(labels[name] for name in spec_fields)
        notes.append(
            ProfileNote(
                "spec_from_catalog",
                f"{fields[:1].upper()}{fields[1:]} ureticinin bildirdigi degerdir "
                f"({spec_profile.name}); olculmedi. Bellek, cekirdek ve RAM bu makinede "
                "olculdu.",
                {
                    "profile": spec_profile.key,
                    "profile_name": spec_profile.name,
                    "variant": "_".join(spec_fields),
                },
            )
        )
    return tuple(notes)
