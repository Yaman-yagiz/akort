"""Yap/satin al: bu donanim kendini amorti eder mi?

Neden tek kosunun fiyati degil
------------------------------
"Bu kosu $0.14'e mal oldu" dogru ama karar verdirmeyen bir cumledir;
elektrik parasi bu olcekte gurultudur. Para birimi cinsinden kiyasin
ISE YARAR hali tek bir kosu degil, TEKRARLAYAN hacimdir: "ayda 50M token
egitiyorsam kendi makinem mi bulut mu".

Fark sudur: kendi donanimda maliyetin BUYUK kismi pesin ve batiktir
(kart parasi), marjinal kismi kucuktur (elektrik). Bulutta tam tersi:
pesin maliyet sifir, marjinal maliyet yuksek. Iki dogru bir noktada
kesisir ve karari veren o nokta ile senin hacmindir.

    kendi  = amortisman/ay + saat x (guc_kW x elektrik_fiyati)
    bulut  = saat x saatlik_kira            (GPU kiralama)
             veya token x token_fiyati      (yonetilen ince ayar API'si)

Basabas noktasi: amortisman / (bulutun saatlik maliyeti - kendi saatlik
marjinal maliyetin).

Neyi bu modul uydurmaz
----------------------
Fiyatlar makineye, ulkeye ve tarihe gore degisir; bu yuzden elektrik
fiyati ve donanim bedeli KULLANICIDAN alinir. Throughput ise uydurulmaz:
platformun kendi kosularindan OLCULUR. Olculmemisse hesap yapilmaz,
"olculmedi" denir.

Referans bulut fiyatlari asagida tarihiyle birlikte durur. Bunlar bir
FIYAT TEKLIFI degil, buyukluk mertebesi isaretidir; kullanici kendi
teklifini gecebilir.
"""

from __future__ import annotations

import statistics
import uuid
from dataclasses import dataclass
from typing import Any, Literal

# Ayda kag saat. 365/12 x 24 = 730.
HOURS_PER_MONTH = 730.0

# Pratikte bir makine ayin tamamini egitimle gecirmez: sogutma, bakim,
# veri hazirligi ve kullanim disi saatler vardir. Bu oranin ustundeki
# talep "mumkun ama gercekci degil" diye isaretlenir.
PRACTICAL_DUTY_CYCLE = 0.70


@dataclass(frozen=True, slots=True)
class CloudOption:
    """Karsilastirilan bulut secenegi."""

    key: str
    name: str
    kind: Literal["per_hour", "per_token"]
    price: float
    """`per_hour` icin saatlik USD; `per_token` icin 1M token basina USD."""

    note: str
    as_of: str


# Referans fiyatlar. Degisir; `as_of` bu yuzden zorunlu alandir.
CLOUD_OPTIONS: list[CloudOption] = [
    CloudOption(
        key="rtx-4090-community",
        name="RTX 4090 kiralama (topluluk bulutu)",
        kind="per_hour",
        price=0.35,
        note="Vast.ai / RunPod community tier; spot benzeri, kesinti riski var.",
        as_of="2025-06",
    ),
    CloudOption(
        key="a100-40gb",
        name="A100 40 GB kiralama",
        kind="per_hour",
        price=1.29,
        note="RunPod secure cloud tipik fiyat.",
        as_of="2025-06",
    ),
    CloudOption(
        key="h100-80gb",
        name="H100 80 GB kiralama",
        kind="per_hour",
        price=2.49,
        note="RunPod secure cloud tipik fiyat.",
        as_of="2025-06",
    ),
    CloudOption(
        key="together-lora-16b",
        name="Together AI LoRA ince ayar (<=16B)",
        kind="per_token",
        price=0.48,
        note="Yonetilen hizmet: kendi egitim betiginizi CALISTIRAMAZSINIZ.",
        as_of="2025-06",
    ),
    CloudOption(
        key="openai-4o-mini",
        name="OpenAI gpt-4o-mini ince ayar",
        kind="per_token",
        price=3.00,
        note="Yonetilen hizmet; model agirliklarini indiremezsiniz.",
        as_of="2025-06",
    ),
]
CLOUD_INDEX = {o.key: o for o in CLOUD_OPTIONS}


# Kiralanan GPU bizim makinemizden hizli olabilir ve isi daha kisa
# surede bitirir. O hizi OLCMEDIGIMIZ icin varsayilan 1.0'dir: hesap,
# bulutun ayni surede kostugunu varsayar. Bu varsayim buluta ONYARGILIDIR
# (gercekte daha az saat, daha az para) ve yanitta acikca soylenir.
DEFAULT_CLOUD_RELATIVE_SPEED = 1.0


def _per_hour_cost(option: CloudOption, tokens_per_second: float) -> float:
    """Secenegin SAATLIK maliyeti.

    Token fiyatli secenekler olculen hizla saate cevrilir: bu makinede bir
    saatte kac token isleniyorsa, bulutta o kadar token'in fiyati odenir.
    Kiyas ancak ayni ISIN maliyeti uzerinden yapilabilir.
    """
    if option.kind == "per_hour":
        return option.price
    tokens_per_hour = tokens_per_second * 3600.0
    return option.price * tokens_per_hour / 1_000_000.0


def analyze(
    *,
    tokens_per_second: float,
    tokens_per_month: float,
    hardware_price: float,
    amortization_months: int,
    electricity_price_per_kwh: float,
    power_watts: float,
    options: list[CloudOption] | None = None,
    currency: str = "USD",
    cloud_relative_speed: float = DEFAULT_CLOUD_RELATIVE_SPEED,
) -> dict[str, Any]:
    """Basabas hesabi.

    `tokens_per_second` platformun kendi kosularindan OLCULMUS olmalidir;
    uydurulmus bir hiz tum tabloyu yanlis yapar.
    """
    if tokens_per_second <= 0:
        raise ValueError("Olculmus throughput gerekli.")
    if amortization_months <= 0:
        raise ValueError("Amortisman suresi pozitif olmali.")

    options = options or CLOUD_OPTIONS
    tokens_per_hour = tokens_per_second * 3600.0
    hours_needed = tokens_per_month / tokens_per_hour if tokens_per_hour else None

    monthly_amortization = hardware_price / amortization_months
    own_per_hour = (power_watts / 1000.0) * electricity_price_per_kwh
    own_electricity = (hours_needed or 0.0) * own_per_hour
    own_total = monthly_amortization + own_electricity

    comparisons: list[dict[str, Any]] = []
    for option in options:
        # Saatlik kiralamada hiz farki SURESI kisaltir; token fiyatinda
        # fark etmez (token basina odenir).
        speed = cloud_relative_speed if option.kind == "per_hour" else 1.0
        cloud_hours = (hours_needed or 0.0) / speed
        cloud_per_hour = _per_hour_cost(option, tokens_per_second)
        cloud_total = cloud_hours * cloud_per_hour
        # Kendi makinemiz hizlanmaz: karsilastirma ayni ISI temel alir,
        # bu yuzden marj bizim saatimize gore olculur.
        margin = cloud_per_hour / speed - own_per_hour
        if margin > 0:
            breakeven_hours = monthly_amortization / margin
            breakeven_tokens = breakeven_hours * tokens_per_hour
        else:
            # Bulutun marjinal maliyeti elektrikten ucuz: hangi hacimde
            # olursa olsun donanim kendini amorti ETMEZ.
            breakeven_hours = None
            breakeven_tokens = None
        comparisons.append(
            {
                "key": option.key,
                "name": option.name,
                "kind": option.kind,
                "price": option.price,
                "as_of": option.as_of,
                "note": option.note,
                "cloud_cost_per_hour": round(cloud_per_hour, 4),
                "cloud_hours_per_month": round(cloud_hours, 1),
                "cloud_cost_per_month": round(cloud_total, 2),
                "delta_per_month": round(cloud_total - own_total, 2),
                "own_is_cheaper": cloud_total > own_total,
                "breakeven_hours_per_month": (
                    round(breakeven_hours, 1) if breakeven_hours is not None else None
                ),
                "breakeven_tokens_per_month": (
                    int(breakeven_tokens) if breakeven_tokens is not None else None
                ),
                "breakeven_reachable": (
                    None
                    if breakeven_hours is None
                    else breakeven_hours <= HOURS_PER_MONTH * PRACTICAL_DUTY_CYCLE
                ),
            }
        )

    capacity_tokens = tokens_per_hour * HOURS_PER_MONTH * PRACTICAL_DUTY_CYCLE
    return {
        "currency": currency,
        # Hesabin bilinen onyargisi. Okuyan kisi bunu gormeden sonuca
        # guvenmemeli; kiralanan kart daha hizliysa bulut daha ucuzdur.
        "assumptions": {
            "cloud_relative_speed": cloud_relative_speed,
            "cloud_speed_is_measured": False,
            "bias": (
                "Kiralanan GPU'nun hizi olculmedi; ayni surede kostugu varsayildi. "
                "Gercekte daha hizli bir kart isi daha kisa surede bitirir, bu "
                "yuzden hesap KENDI DONANIMIN lehine onyargilidir."
                if cloud_relative_speed <= 1
                else "Kiralanan GPU'nun hizi olculmedi; kullanicinin girdigi oran "
                f"({cloud_relative_speed:g} kat) kullanildi."
            ),
            "practical_duty_cycle": PRACTICAL_DUTY_CYCLE,
        },
        "measured": {
            "tokens_per_second": round(tokens_per_second, 2),
            "tokens_per_hour": int(tokens_per_hour),
            "power_watts": power_watts,
        },
        "demand": {
            "tokens_per_month": int(tokens_per_month),
            "hours_per_month": round(hours_needed, 1) if hours_needed is not None else None,
            # Talep makinenin gercekci kapasitesini asiyorsa hesap degil
            # DONANIM yetersizdir; bu, fiyattan once soylenmesi gereken sey.
            "exceeds_capacity": (
                hours_needed is not None and hours_needed > HOURS_PER_MONTH * PRACTICAL_DUTY_CYCLE
            ),
            "practical_capacity_tokens_per_month": int(capacity_tokens),
        },
        "own": {
            "monthly_amortization": round(monthly_amortization, 2),
            "electricity_per_month": round(own_electricity, 2),
            "marginal_cost_per_hour": round(own_per_hour, 4),
            "total_per_month": round(own_total, 2),
            "cost_per_million_tokens": (
                round(own_total / (tokens_per_month / 1_000_000.0), 4)
                if tokens_per_month > 0
                else None
            ),
        },
        "cloud": comparisons,
    }


async def measured_throughput(
    session: Any,
    *,
    project_id: uuid.UUID | None = None,
    base_model_id: uuid.UUID | None = None,
    gpu_model: str | None = None,
) -> dict[str, Any]:
    """Platformun KENDI kosularindan olculmus token/saniye.

    Medyan kullanilir: tek bir hizli veya yavas kosu ortalamayi bozar.
    Olcum yoksa deger uretilmez; cagiran taraf kullaniciya "once bir
    egitim kosun" demelidir.

    Hiz modele ve karta baglidir: `base_model_id` verilirse yalnizca o
    modelin, `gpu_model` verilirse yalnizca o kartta kosan islerin kosulari
    sayilir. Eskiden butun projelerin, butun modellerin ve makinelerin
    medyani aliniyordu (0,5B ile 32B karisik).
    """
    from sqlalchemy import select

    from app.models.enums import JobStatus
    from app.models.infra import ComputeNode
    from app.models.training import TrainingJob, TrainingRun

    stmt = (
        select(TrainingRun.throughput_json, TrainingRun.peak_vram_mb)
        .join(TrainingJob, TrainingJob.id == TrainingRun.job_id)
        .where(TrainingRun.is_mock.is_(False))
        # Yalnizca tamamlanan kosular: yarida kesilen ya da dusen kosunun hizi
        # isinma ve yukleme payini tasir (arayuz de "tamamlanmis kosular" der).
        .where(TrainingJob.status == str(JobStatus.COMPLETED))
    )
    if project_id is not None:
        stmt = stmt.where(TrainingRun.project_id == project_id)
    if base_model_id is not None:
        stmt = stmt.where(TrainingJob.base_model_id == base_model_id)
    if gpu_model:
        stmt = stmt.join(ComputeNode, ComputeNode.id == TrainingJob.node_id).where(
            ComputeNode.gpu_model == gpu_model
        )
    rows = (await session.execute(stmt)).all()

    values = [
        float(throughput["tokens_per_sec"])
        for throughput, _ in rows
        if isinstance(throughput, dict)
        and isinstance(throughput.get("tokens_per_sec"), int | float)
        and float(throughput["tokens_per_sec"]) > 0
    ]
    scope = {
        "base_model_id": str(base_model_id) if base_model_id else None,
        "gpu_model": gpu_model,
    }
    if not values:
        return {"measured": False, "run_count": 0, "tokens_per_second": None, **scope}
    return {
        **scope,
        "measured": True,
        "run_count": len(values),
        "tokens_per_second": round(statistics.median(values), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }
