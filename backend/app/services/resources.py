"""Bir kosunun TUKETTIGI kaynagin toplanmasi.

Platform su ana kadar kaynak verisini kaydediyor ama HICBIR YERDE
toplamiyordu: sure, tepe VRAM, token/saniye ve FLOP ayri ayri duruyor,
"bu kosu ne kadar veri gordu, ne kadar GPU-saat yedi" sorusu
yanitlanmiyordu.

Burada yeni bir olcum YAPILMAZ; var olan alanlar birlestirilir. Bu yuzden
migration gerekmez ve gecmis kosular da geriye donuk toplanabilir.

Para birimi bilincli olarak YOKTUR. Olculen gercek hizla 10M token 6.1
saat surer ve bir RTX 4060'in o sureteki elektrigi 14 senttir; "bu kosu
$0.14'e mal oldu" dogru ama karar verdirmeyen bir cumledir. Karar
verdiren rakamlar token, GPU-saat ve enerjidir. Para birimi cinsinden
kiyas TEK KOSU icin degil, yap/satin al karari icin anlamlidir; o hesap
`app/services/make_or_buy.py` icindedir.

Enerji ve kapsama
-----------------
Guc anlik orneklenir, enerji ise zamana gore integraldir. Ama telemetri
her zaman kosunun TAMAMINI kapsamaz: bu makinede 351 ornegin yalnizca
19'unda guc degeri var (MPS guc sayaci vermez). O 19 ornegi yamuk
kuraliyla toplayip sonucu "kosunun enerjisi" diye sunmak, olculmemis bir
degeri olculmus gibi gostermektir. Bu yuzden integral yalnizca ARALIKSIZ
olculen pencereler uzerinden alinir, kapsama orani ayrica raporlanir ve
kapsama esigin altindaysa toplam enerji iddia EDILMEZ.
"""

from __future__ import annotations

import itertools
import statistics
from typing import Any

# Watt-saat -> kilowatt-saat
WH_PER_KWH = 1000.0

# Iki ornek arasindaki bosluk, tipik ornekleme araliginin bu katindan
# buyukse arada olcum YOKTUR: telemetri kesilmistir. Yamuk kurali o
# bosluga sabit guc varsayimi uydurur, bu yuzden aralik atlanir.
GAP_TOLERANCE = 3.0

# Ornekleme araligi bilinmiyorsa (tek aralik) kullanilacak taban. Worker
# telemetriyi ~5 saniyede bir yazar; 60 saniyelik bir bosluk kesintidir.
FALLBACK_GAP_SECONDS = 60.0

# Olculen pencerelerin kosu suresine orani bunun altindaysa toplam enerji
# BILDIRILMEZ. Kosunun ucte birini olcup tamamini soylemek yanlis olur.
MIN_COVERAGE = 0.80

# Sebeke karbon yogunlugu (gCO2e/kWh), yillik ORTALAMA degerler.
# Kaynak: Ember, Global Electricity Review 2024 (2023 yili verisi).
# Bunlar gercek zamanli degil, yillik ortalamadir; saatlik dalgalanma
# +-%50 olabilir. Rakam bir buyukluk mertebesi isaretidir.
GRID_CARBON_INTENSITY: dict[str, int] = {
    "TR": 437,
    "EU": 242,
    "DE": 381,
    "FR": 56,
    "US": 369,
    "WORLD": 480,
}
CARBON_SOURCE = "Ember Global Electricity Review 2024 (2023 yillik ortalama)"
CARBON_AS_OF = 2023


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


# --- GPU-saat: TEK tanim -----------------------------------------------------
#
# Eskiden ayni ad iki farkli sayiydi: pano `total_gpu_hours` tum zamanlarin
# TUM kosularini (demo/mock dahil, 608 sn) topluyordu; kota ise sahipsiz
# kalan (orphaned, suresi NULL) kosulari HIC saymiyordu. Tanim artik
# burada; pano ve kota ayni kosu basina kurali kullanir, yalnizca
# DONEMLERI farklidir (pano: tum zamanlar, kota: bu takvim ayi, UTC).

ACTIVE_RUN_STATUSES = frozenset({"preparing", "running"})

GPU_HOURS_DEFINITION = (
    "Kosu basina GPU-saniye: biten kosuda olculen sure; suren kosuda baslangictan bu "
    "yana gecen sure; sahipsiz kalan kosuda (sure yazilmadan kopmus) baslangictan son "
    "kalp atisina kadar; demo (mock) kosularda 0. GPU-saat = toplam / 3600. Tek "
    "hizlandiricili dugumde kosu suresi GPU suresine esittir."
)


def gpu_seconds_expression(now: Any) -> Any:
    """Kosunun GPU-saniyesi (`GPU_HOURS_DEFINITION`) SQL ifadesi; TrainingRun JOIN TrainingJob.

    Kosunun baslangici `TrainingRun.created_at`tir: kosu satiri isin
    baslatildigi transaction'da olusur. `TrainingJob.started_at` yeniden
    denemede ezilir; eski kosularin baslangici olarak kullanilamaz.
    """
    from sqlalchemy import Float, case, cast, func, literal

    from app.models.training import TrainingJob, TrainingRun

    started = TrainingRun.created_at
    elapsed_now = func.extract("epoch", literal(now) - started)
    until_heartbeat = func.extract("epoch", TrainingRun.last_heartbeat_at - started)
    return case(
        (TrainingRun.is_mock.is_(True), 0.0),
        (
            TrainingRun.duration_seconds.is_not(None),
            func.greatest(cast(TrainingRun.duration_seconds, Float), 0.0),
        ),
        (
            TrainingJob.status.in_(sorted(ACTIVE_RUN_STATUSES)),
            func.greatest(cast(elapsed_now, Float), 0.0),
        ),
        (
            TrainingRun.last_heartbeat_at.is_not(None),
            func.greatest(cast(until_heartbeat, Float), 0.0),
        ),
        else_=0.0,
    )


def gpu_hours(seconds: float | None) -> float | None:
    return round(seconds / 3600, 4) if seconds else None


# --- Tepe bellek: NE olculdugu acikca ---------------------------------------


def peak_memory_label(
    peak_mb: int | None,
    backend: str | None,
    *,
    unified_memory: bool = False,
    method: str | None = None,
) -> dict[str, Any] | None:
    """`peak_vram_mb` sayisinin NEYI olctugu.

    Ayni alan uc farkli olcumden gelir; etiket sayinin yaninda tasinir:

    - Mac (MPS): egitim surec agacinin RSS toplami. GPU bellek olcumu DEGILDIR.
    - Cok yuvada (`process`): egitim surecinin kendi bildirimi; torch
      ayiricisinin tepesi, birlesik bellekte buna surecin RSS tepesi eklenir.
    - Tek yuvada (`device_delta`): cihaz kullanimindaki artis (isten onceki
      kullanim dusulur). Birlesik bellekte (DGX Spark) bu SISTEM belleginin
      artisidir; ayni anda calisan baska isler de girer.

    Eskiden birlesik bellekli her makine (Linux GB10 dahil) Mac'in "Metal/RSS"
    metniyle etiketleniyordu.
    """
    if peak_mb is None:
        return None
    kind = (backend or "").lower()
    if kind == "mps" or method == "process_rss":
        return {
            "value_mb": peak_mb,
            "kind": "process_rss",
            "label": (
                "Egitim surec agacinin yerlesik bellek (RSS) tepe degeri; Apple Silicon'da "
                "ayri VRAM sayaci yok. GPU VRAM olcumu DEGILDIR: Metal tahsisleri tam "
                "yansimayabilir, paylasimli sayfalar iki kez sayilabilir."
            ),
        }
    if kind in {"cuda", "rocm"}:
        if method == "process":
            return {
                "value_mb": peak_mb,
                "kind": "process_unified" if unified_memory else "process_allocator",
                "label": (
                    "Egitim surecinin bildirdigi tepe: torch ayiricisinin tepesi + surecin RSS "
                    "tepesi (birlesik bellekte ikisi ayni havuzdandir; RSS paylasilan kutuphane "
                    "sayfalarini da sayar)."
                    if unified_memory
                    else "Egitim surecinin bildirdigi tepe: torch ayiricisinin ayirdigi GPU "
                    "bellegi."
                ),
            }
        if unified_memory:
            return {
                "value_mb": peak_mb,
                "kind": "unified_device_delta",
                "label": (
                    "Birlesik bellekte sistem bellegi kullaniminin isten onceki degere gore "
                    "tepe artisi; egitim surecinin host bellegi dahil. Ayni anda baska isler "
                    "ya da oturumlar bellek kullandiysa onlar da sayiya girer."
                ),
            }
        return {
            "value_mb": peak_mb,
            "kind": "gpu_memory" if method != "device_total" else "gpu_memory_total",
            "label": (
                "Surucu (NVML/ROCm SMI) ile olculen GPU bellek kullaniminin isten onceki "
                "degere gore tepe artisi."
                if method != "device_total"
                else "Surucu ile olculen GPU bellek kullaniminin tepe degeri (isten onceki "
                "kullanim olculemedi; masaustu ve baska surecler dahil)."
            ),
        }
    return {
        "value_mb": peak_mb,
        "kind": "unknown",
        "label": "Olcum kaynagi bilinmiyor (hizlandirici arka ucu kayitli degil).",
    }


def _power_points(samples: list[dict[str, Any]]) -> list[tuple[float, float]]:
    points = [
        (float(s["ts"]), power)
        for s in samples
        if s.get("ts") is not None and (power := _numeric(s.get("power_watts"))) is not None
    ]
    points.sort(key=lambda p: p[0])
    return points


def _gap_limit(points: list[tuple[float, float]]) -> float:
    """Kesinti sayilacak bosluk esigi, ornekleme ritminden turetilir."""
    intervals = [t1 - t0 for (t0, _), (t1, _) in itertools.pairwise(points) if t1 > t0]
    if not intervals:
        return FALLBACK_GAP_SECONDS
    return max(statistics.median(intervals) * GAP_TOLERANCE, 1.0)


def integrate_power(
    samples: list[dict[str, Any]], *, window: tuple[float, float] | None = None
) -> dict[str, Any]:
    """Guc orneklerinden enerji (Wh) ve OLCUM KAPSAMASI.

    Doner: `wh` (olculen pencerelerin toplami), `covered_seconds` (o
    pencerelerin suresi), `sample_count`. Kesintiler atlanir; bu yuzden
    `wh` yalnizca `covered_seconds` kadarlik sureye aittir ve cagiran
    taraf bunu kosu suresiyle kiyaslamalidir.

    `window` (baslangic, bitis) verilirse integral KOSU PENCERESINE
    kirpilir; pencere disina tasan araliklarin yalnizca iceride kalan
    kismi (sinirda dogrusal ara degerle) sayilir. Eskiden telemetri
    kosudan uzun oldugunda kapsama 1.98 cikabiliyordu: kosuya ait olmayan
    enerji kosuya yaziliyordu.
    """
    points = _power_points(samples)
    if len(points) < 2:
        return {"wh": None, "covered_seconds": 0.0, "sample_count": len(points)}

    limit = _gap_limit(points)
    total_wh = 0.0
    covered = 0.0
    for (t0, p0), (t1, p1) in itertools.pairwise(points):
        seconds = t1 - t0
        if seconds <= 0 or seconds > limit:
            continue
        start, end = t0, t1
        if window is not None:
            start, end = max(t0, window[0]), min(t1, window[1])
            if end <= start:
                continue
        slope = (p1 - p0) / seconds
        power_start = p0 + slope * (start - t0)
        power_end = p0 + slope * (end - t0)
        total_wh += (power_start + power_end) / 2 * (end - start)
        covered += end - start
    return {
        "wh": round(total_wh / 3600, 4) if total_wh > 0 else None,
        "covered_seconds": round(covered, 2),
        "sample_count": len(points),
    }


def carbon_grams(energy_kwh: float | None, region: str) -> dict[str, Any] | None:
    """Enerjinin karbon karsiligi.

    Enerji olculmediyse karbon da YOKTUR - tahmini bir sebeke degeriyle
    olculmemis bir enerjiyi carpmak iki katmanli bir uydurma olurdu.
    """
    if energy_kwh is None:
        return None
    key = (region or "").upper()
    intensity = GRID_CARBON_INTENSITY.get(key)
    if intensity is None:
        return None
    return {
        "grams_co2e": round(energy_kwh * intensity, 3),
        "region": key,
        "intensity_g_per_kwh": intensity,
        "source": CARBON_SOURCE,
        "as_of": CARBON_AS_OF,
    }


# Pencere bilinmediginde telemetri suresi kosu suresini bu orandan fazla
# asarsa kapsama hesaplanamaz: olculen enerjinin ne kadarinin kosuya ait
# oldugu bilinmez. Kucuk asim (saniye yuvarlamasi) tolere edilir.
COVERAGE_OVERRUN_TOLERANCE = 1.05


def energy_summary(
    samples: list[dict[str, Any]],
    *,
    duration_seconds: float | None,
    total_samples: int | None = None,
    region: str = "TR",
    window_start: float | None = None,
) -> dict[str, Any]:
    """Enerji blogu: deger, kapsama ve olculmediyse NEDENI.

    Sure bilinmiyorsa (kosu SURUYOR) enerji "olculdu" SAYILMAZ: eskiden
    `duration_seconds` None iken kapsama kontrolu atlaniyor ve suren bir
    kosunun o ana kadarki kismi kosunun enerjisi gibi sunuluyordu.
    `window_start` verilirse telemetri [baslangic, baslangic + sure]
    penceresine kirpilir; kapsama boylece 1'i asamaz.
    """
    duration = float(duration_seconds) if duration_seconds and duration_seconds > 0 else None
    window = (
        (float(window_start), float(window_start) + duration)
        if window_start is not None and duration is not None
        else None
    )
    integral = integrate_power(samples, window=window)
    power_samples = int(integral["sample_count"])
    covered = float(integral["covered_seconds"])
    coverage = round(covered / duration, 4) if duration and covered > 0 else None

    block: dict[str, Any] = {
        "measured": False,
        "reason": None,
        "wh": None,
        "kwh": None,
        "power_sample_count": power_samples,
        "telemetry_sample_count": (
            int(total_samples) if total_samples is not None else len(samples)
        ),
        "covered_seconds": covered or None,
        "coverage_ratio": coverage,
        "carbon": None,
    }

    if integral["wh"] is None:
        block["reason"] = "power_not_reported" if power_samples < 2 else "no_continuous_window"
        return block
    if duration is None:
        # Kosu bitmeden toplam enerji yoktur; o ana kadarki deger tasinir
        # ama KOSUNUN enerjisi degildir.
        block["reason"] = "run_in_progress"
        block["wh"] = integral["wh"]
        return block
    if coverage is not None and coverage > 1.0:
        if window is None and coverage > COVERAGE_OVERRUN_TOLERANCE:
            # Pencere bilinmeden kirpilamaz: olculen enerjinin kosuya ait
            # kismi bilinmiyor. Kapsamayi 1'e yuvarlamak uydurma olurdu.
            block["reason"] = "telemetry_exceeds_run"
            block["wh"] = integral["wh"]
            block["coverage_ratio"] = None
            return block
        # Pencereyle kirpilmis kapsama ancak saniye yuvarlamasi kadar asar.
        coverage = 1.0
        block["coverage_ratio"] = coverage
    if coverage is not None and coverage < MIN_COVERAGE:
        # Olculen pencere kosunun kucuk bir parcasi. Deger tasinir ama
        # KOSUNUN ENERJISI DEGILDIR; bu yuzden `measured` False kalir.
        block["reason"] = "partial_coverage"
        block["wh"] = integral["wh"]
        return block

    wh = float(integral["wh"])
    block["measured"] = True
    block["wh"] = round(wh, 4)
    block["kwh"] = round(wh / WH_PER_KWH, 6)
    block["carbon"] = carbon_grams(block["kwh"], region)
    return block


def summarize(
    *,
    duration_seconds: int | None,
    throughput: dict[str, Any] | None,
    final_metrics: dict[str, Any] | None,
    peak_vram_mb: int | None = None,
    peak_host_ram_mb: int | None = None,
    telemetry: list[dict[str, Any]] | None = None,
    region: str = "TR",
    window_start: float | None = None,
    accelerator_backend: str | None = None,
    unified_memory: bool = False,
    is_mock: bool = False,
    peak_method: str | None = None,
) -> dict[str, Any]:
    """Kosunun kaynak ozeti. Hesaplanamayan alan None kalir, uydurulmaz."""
    throughput = throughput or {}
    final_metrics = final_metrics or {}
    telemetry = telemetry or []

    duration = _numeric(duration_seconds)
    tokens_per_second = _numeric(throughput.get("tokens_per_sec"))
    energy = energy_summary(
        telemetry, duration_seconds=duration, region=region, window_start=window_start
    )

    return {
        "duration_seconds": int(duration) if duration is not None else None,
        # Pano ve kota ile AYNI kosu basina tanim (demo kosu GPU tuketmez).
        "gpu_hours": None if is_mock else gpu_hours(duration),
        "gpu_hours_definition": GPU_HOURS_DEFINITION,
        "peak_vram_mb": peak_vram_mb,
        "peak_memory": peak_memory_label(
            peak_vram_mb, accelerator_backend, unified_memory=unified_memory, method=peak_method
        ),
        # Is konteynerinin host bellek tepesi (cgroup anon + shmem).
        "peak_host_ram_mb": peak_host_ram_mb,
        "tokens_per_second": tokens_per_second,
        # Egitimin gordugu toplam token. Kosu boyunca olculen ortalama
        # hizdan turetilir, bu yuzden bir TAHMINDIR ve oyle isaretlenir.
        "total_tokens": (
            int(tokens_per_second * duration)
            if tokens_per_second is not None and duration
            else None
        ),
        "total_tokens_is_estimate": True,
        "total_flops": _numeric(final_metrics.get("train/total_flos")),
        # Eski alanlar: yalnizca enerji GERCEKTEN olculduyse dolar.
        "energy_wh": energy["wh"] if energy["measured"] else None,
        "energy_kwh": energy["kwh"],
        "energy": energy,
    }


async def run_usage(session: Any, run: Any) -> dict[str, Any]:
    """Bir kosunun kaynak ozeti - telemetriyi okuyup `summarize`'a verir.

    Bu okuma IKI yerde ayni sekilde kopyalanmisti (kosu API'si ve kosu
    raporu). Ucuncu okuyucu (uyum dosyasi) eklenirken tek yere alindi:
    enerji hesabi uc yerde farkli kosullarla yapilsaydi ayni kosu icin
    ekranda, raporda ve dosyada farkli enerji degerleri gorunebilirdi.
    """
    from sqlalchemy import select

    from app.core.config import settings
    from app.models.infra import ComputeNode
    from app.models.training import GpuTelemetry, TrainingJob

    rows = (
        await session.execute(
            select(GpuTelemetry.ts, GpuTelemetry.power_watts)
            .where(GpuTelemetry.run_id == run.id)
            .order_by(GpuTelemetry.ts)
        )
    ).all()
    node = (
        await session.execute(
            select(ComputeNode.backend, ComputeNode.unified_memory)
            .join(TrainingJob, TrainingJob.node_id == ComputeNode.id)
            .where(TrainingJob.id == run.job_id)
        )
    ).first()
    created_at = getattr(run, "created_at", None)
    return summarize(
        duration_seconds=run.duration_seconds,
        throughput=run.throughput_json,
        final_metrics=run.final_metrics_json,
        peak_vram_mb=run.peak_vram_mb,
        peak_host_ram_mb=getattr(run, "peak_host_ram_mb", None),
        telemetry=[{"ts": ts.timestamp(), "power_watts": power} for ts, power in rows],
        region=settings.carbon_intensity_region,
        # Telemetri KOSU PENCERESINE kirpilir: kosu satiri isin baslatildigi
        # anda olusur ve sure o andan olculur (bkz. runner._record_outcome).
        window_start=created_at.timestamp() if created_at is not None else None,
        accelerator_backend=node.backend if node is not None else None,
        unified_memory=bool(node.unified_memory) if node is not None else False,
        is_mock=bool(getattr(run, "is_mock", False)),
        peak_method=getattr(run, "peak_vram_method", None),
    )
