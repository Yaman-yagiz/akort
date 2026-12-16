"""Surec basina CUDA bellek tavani (birlesik bellek guvenligi).

Neden: NVIDIA DGX Spark'ta (GB10) GPU ve CPU ayni ~119.7 GiB'lik havuzu
paylasir. Orada `cudaMalloc` surucude yer kalmayana dek basarir; cgroup
(`docker --memory`) CUDA tahsisini SAYMAZ. Bellegi tasiran bir egitim
Python `OutOfMemoryError` uretmek yerine host'u kilitleyebilir (SSH dahil
her sey donar, guc dongusu gerekir) ve platformun OOM tespiti / otomatik
kucultme dongusu hic tetiklenmez.

`torch.cuda.set_per_process_memory_fraction` torch'un kendi ayiricisina
bir tavan koyar: asim, surucuye gitmeden `torch.OutOfMemoryError` olur.
Egitim betikleri bunu zaten yakalayip exit 2 (OOM) ile cikar ve platform
isi `oom` olarak kapatip daha kucuk bir konfigurasyonla yeniden dener.

Kapsam siniri: tavan YALNIZCA torch ayiricisini kapsar. cuBLAS/cuDNN
calisma alanlari, NCCL ve torch disi kutuphanelerin (or. vLLM'in ayri
motor sureci) tahsisleri disarida kalir; bu yuzden oran %100'e yakin
secilmez. vLLM icin ayri hesap vardir (export/vllm_export.py).

Deger platformdan ortam degiskeniyle gelir (`local-docker` saglayicisi,
TRAINING_CUDA_MEMORY_FRACTION). Degisken yoksa hicbir sey yapilmaz ve
torch ICE AKTARILMAZ: torch'suz sablonlar (tablo) ve macOS host yolu
etkilenmez.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ENV_FRACTION = "MTP_CUDA_MEMORY_FRACTION"

# Bu oranin altindaki tavan anlamsizdir (model bile yuklenemez); yanlis
# yazilmis bir degerin (or. "5" yerine "0.05") sessizce uygulanmasini onler.
MIN_FRACTION = 0.05


def parse_fraction(raw: str | None) -> float | None:
    """Ortam degiskenini dogrular. Gecersiz, bos ya da kapali (0) ise None."""
    if raw is None or not str(raw).strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if value <= 0 or value > 1:
        return None
    return max(value, MIN_FRACTION)


def apply_cuda_memory_limit(
    env: Mapping[str, str] | None = None, *, torch_module: Any | None = None
) -> float | None:
    """Tavani uygular; uygulanan orani (ya da None) dondurur. Asla hata atmaz."""
    source = os.environ if env is None else env
    fraction = parse_fraction(source.get(ENV_FRACTION))
    if fraction is None:
        return None
    torch = torch_module
    if torch is None:
        try:
            import torch
        except ImportError:
            return None
    try:
        if not torch.cuda.is_available():
            return None
        device = torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        total_mb = torch.cuda.get_device_properties(device).total_memory / (1024 * 1024)
    except Exception as exc:  # guvenlik onlemi egitimi durdurmaz
        print(f"[memory_guard] CUDA bellek tavani uygulanamadi: {exc}", flush=True)
        return None
    print(
        f"[memory_guard] CUDA bellek tavani: oran {fraction:g} "
        f"(~{int(total_mb * fraction)} / {int(total_mb)} MB). Asim OOM (exit 2) olur.",
        flush=True,
    )
    return fraction


def prefer_pread_loading(
    env: Mapping[str, str] | None = None, *, modeling_utils: Any | None = None
) -> bool:
    """Birlesik bellekte transformers'in safetensors okumasini `pread`'e cevirir.

    transformers 5 her parcayi `safe_open(..., backend="mmap")` ile acar ve
    tutamaklari yukleme bitene dek kapatmaz. mmap yolunda okunan her tensorun
    sayfasi tutamak acik kaldikca anon bellekte durur: model agirliklari GPU'ya
    tasinirken bir kopyasi da CPU'da birikir. Ayrik GPU'da bu host RAM'dir ve
    yukleme sonunda geri verilir; birlesik bellekte GPU kopyasiyla ayni
    havuzdadir ve tepe modelin iki katidir (Spark, 2026-10-14: Qwen2.5-7B
    yuklerken anon 15 GB, cihaz kullanimi 30 GB; 32B'de ~130 GB, havuz 121 GB).
    `pread` yolunda tepe en buyuk tek tensor kadardir (1,5B: mmap +2.946 MB,
    pread +890 MB). Yalnizca `backend="mmap"` istekleri degisir.
    """
    source = os.environ if env is None else env
    if str(source.get("MTP_UNIFIED_MEMORY") or "") != "1":
        return False
    module = modeling_utils
    if module is None:
        try:
            from transformers import modeling_utils as module
        except Exception:  # transformers'siz sablon (tablo) ya da eski surum
            return False
    original = getattr(module, "safe_open", None)
    if original is None or getattr(original, "_mtp_pread", False):
        return False

    def safe_open(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("backend") == "mmap":
            kwargs["backend"] = "pread"
        return original(*args, **kwargs)

    safe_open._mtp_pread = True  # type: ignore[attr-defined]
    module.safe_open = safe_open
    print(
        "[memory_guard] Birlesik bellek: agirliklar safetensors'tan pread ile okunur "
        "(mmap yolu yukleme boyunca modelin bir kopyasini CPU'da tutar).",
        flush=True,
    )
    return True


def report_host_memory_limit(env: Mapping[str, str] | None = None) -> int | None:
    """Platformun koydugu host RAM sinirini (cgroup) is gunlugune yazar.

    Sinir platformdadir (`training_job_memory_limit_mb`); burada yalnizca
    gorunur kilinir: OOMKilled ile kapanan bir iste kullanici neyi astigini
    gunlukte gorur. Degisken yoksa ya da gecersizse hicbir sey yazmaz.
    """
    source = os.environ if env is None else env
    try:
        limit = int(str(source.get("MTP_HOST_MEMORY_LIMIT_MB") or "0"))
    except ValueError:
        return None
    if limit <= 0:
        return None
    print(
        f"[memory_guard] Host RAM siniri: {limit} MB (cgroup). Asimda konteyner "
        "durdurulur (OOMKilled).",
        flush=True,
    )
    return limit


# --- vLLM (vllm-ready export dogrulamasi) --------------------------------

# Eski sabit deger. Ayrik GPU'da makul; birlesik bellekte (DGX Spark) oran
# TUM sistem bellegine uygulanir ve isletim sistemine pay birakmaz -> host
# kilitlenmesi (BUG-DEPLOY-12). Platform ust siniri
# VLLM_GPU_MEMORY_UTILIZATION ayarindan gecirir.
DEFAULT_GPU_MEMORY_UTILIZATION = 0.85
MIN_UTILIZATION = 0.05
MAX_UTILIZATION = 0.95
DEFAULT_HOST_RESERVE_MB = 8192
# Ayrik GPU'da vLLM acilista istenen pay (oran x toplam) o anki BOS bellekten
# buyukse baslamayi reddeder. Masaustu ve baska surecler karti paylasir
# (Arch, RTX 4060: 7.7 GiB'in 5.87'si bos, 0.85 -> 6.54 GiB istendi). Pay,
# motor surecinin kendi CUDA baglami icindir (olcum ondan ONCE yapilir).
DEFAULT_GPU_RESERVE_MB = 768


def read_gpu_memory() -> dict[str, int]:
    """Gorunen ilk GPU'nun bos/toplam bellegi (MB), NVML ile; okunamazsa {}.

    torch ile okunmaz: ust surecte bir CUDA baglami acar ve vLLM motor
    surecine kalan bellegi ~300 MB daraltir. Tek GPU'da NVML ve CUDA sirasi
    aynidir; CUDA_VISIBLE_DEVICES'in ilk sayisal girdisi gozetilir.
    """
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        try:
            first = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip()
            index = int(first) if first.isdigit() else 0
            info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(index))
            return {
                "free": int(info.free) // (1024 * 1024),
                "total": int(info.total) // (1024 * 1024),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return {}


def process_memory_peak(env: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    """Bu surecin kendi bellek tepesi (MB); torch yuklu degilse ya da CUDA yoksa None.

    Platform isin tepesini cihaz kullaniminin isten onceki degerden farkiyla
    olcer. Birden fazla is ayni anda kosarken bu fark oteki islerin bellegini de
    icerir; tepe ve ondan ogrenilen bellek tahmini sisip bozulur. Surecin kendi
    olcumu yalnizca kendisidir: torch ayiricisinin ayirdigi tepe ve surecin RSS
    tepesi. Birlesik bellekte ikisi ayni havuzdan yer (cgroup CUDA'yi saymaz),
    toplam isin payidir; ayrik GPU'da yalnizca ayirici sayilir.

    torch ICE AKTARILMAZ: yuklu degilse (torch'suz sablon) olcum yoktur.
    """
    import sys

    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return None
        cuda_mb = int(torch.cuda.max_memory_reserved()) // (1024 * 1024)
    except Exception:
        return None
    try:
        import resource

        # Linux'ta ru_maxrss kB'dir.
        rss_mb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) // 1024
    except Exception:
        rss_mb = 0
    source = os.environ if env is None else env
    return {
        "cuda_reserved_peak_mb": cuda_mb,
        "rss_peak_mb": rss_mb,
        "unified_memory": str(source.get("MTP_UNIFIED_MEMORY") or "") == "1",
    }


def read_meminfo(path: str = "/proc/meminfo") -> dict[str, int]:
    """/proc/meminfo -> {alan: MB}. Konteyner icinde de host degerleridir."""
    values: dict[str, int] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return values
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            # Degerler kB'dir.
            values[name.strip()] = int(parts[0]) // 1024
    return values


def _float(source: Mapping[str, str], key: str) -> float | None:
    try:
        return float(source.get(key) or "")
    except ValueError:
        return None


def vllm_gpu_memory_utilization(
    env: Mapping[str, str] | None = None,
    meminfo: Mapping[str, int] | None = None,
    gpu_memory: Mapping[str, int] | None = None,
) -> tuple[float, str]:
    """vLLM `gpu_memory_utilization` ve nasil bulundugu.

    1. Ust sinir: MTP_VLLM_GPU_MEMORY_UTILIZATION (platform ayari), gecersizse
       0.85. [0.05, 0.95] disi deger varsayilana duser.
    2. Surec basina CUDA tavani verilmisse (MTP_CUDA_MEMORY_FRACTION) oran
       ondan buyuk olamaz.
    3. Birlesik bellekte (MTP_UNIFIED_MEMORY=1) oran TUM havuza uygulanir;
       bu yuzden o anki bos bellekten isletim sistemi payi dusulerek
       HESAPLANIR: (MemAvailable - pay) / MemTotal. Egitim ya da baska bir
       is bellegi tutuyorsa oran kendiliginden kuculur.
    4. Ayrik GPU'da oran kartin o anki bos belleginden buyuk olamaz:
       (bos - MTP_GPU_MEMORY_RESERVE_MB) / toplam. GPU bilgisi okunamazsa
       (NVML yok) bu adim atlanir.
    """
    source = os.environ if env is None else env
    value = _float(source, "MTP_VLLM_GPU_MEMORY_UTILIZATION")
    if value is None or not MIN_UTILIZATION <= value <= MAX_UTILIZATION:
        value = DEFAULT_GPU_MEMORY_UTILIZATION
    basis = "ayar"
    cap = _float(source, "MTP_CUDA_MEMORY_FRACTION")
    if cap is not None and 0.0 < cap < value:
        value, basis = cap, "surec-tavani"
    if str(source.get("MTP_UNIFIED_MEMORY") or "") == "1":
        info = read_meminfo() if meminfo is None else meminfo
        total = info.get("MemTotal") or 0
        available = info.get("MemAvailable")
        reserve = _float(source, "MTP_HOST_MEMORY_RESERVE_MB")
        reserve_mb = DEFAULT_HOST_RESERVE_MB
        if reserve is not None and reserve >= 0:
            reserve_mb = int(reserve)
        if total > 0 and available is not None:
            computed = (available - reserve_mb) / total
            if computed < value:
                value, basis = computed, "birlesik-bellek-bos-alan"
    else:
        gpu = read_gpu_memory() if gpu_memory is None else gpu_memory
        gpu_total, gpu_free = gpu.get("total") or 0, gpu.get("free")
        gpu_reserve = _float(source, "MTP_GPU_MEMORY_RESERVE_MB")
        reserve_gpu_mb = DEFAULT_GPU_RESERVE_MB
        if gpu_reserve is not None and gpu_reserve >= 0:
            reserve_gpu_mb = int(gpu_reserve)
        if gpu_total > 0 and gpu_free is not None:
            computed = (gpu_free - reserve_gpu_mb) / gpu_total
            if computed < value:
                value, basis = computed, "ayrik-gpu-bos-alan"
    if value < MIN_UTILIZATION:
        where = "birlesik bellek" if basis == "birlesik-bellek-bos-alan" else "GPU"
        raise RuntimeError(
            f"vLLM dogrulamasi icin yeterli bos bellek yok ({where}). "
            "Calisan egitimin ya da oturumun bitmesini bekleyin ya da dogrulamayi "
            "kapatin (verify_load)."
        )
    return round(value, 3), basis


# vLLM acilis denetiminin MemFree'nin ne kadarini kullanacagi (olcum payi).
STARTUP_FREE_MARGIN = 0.9


def unified_startup_utilization(
    utilization: float, meminfo: Mapping[str, int] | None = None
) -> float:
    """Birlesik bellekte vLLM'in acilis denetimine verilecek oran.

    vLLM acilirken `torch.cuda.mem_get_info()` bos bellegini `toplam x oran` ile
    karsilastirir ve azsa acilmaz. GB10'da bu bos bellek MemFree'dir; dosya
    onbellegi (geri alinabilir) icinde degildir. Canli (2026-10-14, DGX Spark):
    MemAvailable 115 GB iken CUDA 121,6 GB'in 26,7 GB'ini bos gosterdi; bostan
    20 GB fazla tahsis cekirdegin onbellegi bosaltmasiyla basarili oldu.

    KV onbellegi bayt olarak verildiginde (`--kv-cache-memory-bytes`) oran
    yalnizca bu denetimde kullanilir; o anki MemFree'ye sigacak kadar
    dusurulur. KV boyutu platformun hesabidir, orana bagli degildir.
    """
    info = read_meminfo() if meminfo is None else meminfo
    total, free = info.get("MemTotal") or 0, info.get("MemFree")
    if total <= 0 or free is None:
        return utilization
    fits = free * STARTUP_FREE_MARGIN / total
    return round(max(0.01, min(utilization, fits)), 3)
