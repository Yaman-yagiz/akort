"""Olcum belirsizligi: guven araligi ve ayirt edilebilirlik.

Neden bu modul var
------------------
Platform `accuracy: 0.882353` yaziyordu. 51 ornekte bu degerin %95 guven
araligi [0.766, 0.945] - yani +-8.9 puan. Alti ondalik basamakla yazilan
bir sayinin belirsizligi dokuz puandi.

Bu, sozlesmenin "olculmemis deger uydurulmaz" ilkesinin diger yuzudur:
deger uydurulmuyor ama OLCULDUGUNDEN HASSAS gosteriliyordu.

Daha agiri promote kapisiydi: iki modeli bu sayilarla karsilastiriyor ve
farkin gurultu olup olmadigini soylemiyordu. 51 ornekte 0.85 ile 0.90
ayirt EDILEMEZ; bunun icin yaklasik 500 ornek gerekir.

Iki yontem
----------
`wilson_interval` oranlar icindir (accuracy gibi): kapali formul, hizli ve
kucuk orneklemde normal yaklasimdan dogru. Wald araligi (p +- z*se) kucuk
n'de araligi sinirlarin disina tasirir; Wilson tasirmaz.

`bootstrap_ci` her metrik icin calisir (F1, WER, nDCG...): tahminler
yerine koyarak yeniden orneklenir ve metrik her seferinde yeniden
hesaplanir. F1 bir oran DEGILDIR, bu yuzden Wilson ona uygulanmaz.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

# Varsayilan guven seviyesi. Degistirilirse `Z_SCORES` genisletilmeli.
DEFAULT_LEVEL = 0.95

# Yaygin seviyelerin z degerleri. Tablo kullanilir cunku `scipy` bu
# katmanin bagimliligi degildir ve tek bir sayi icin eklenmesi anlamsiz.
Z_SCORES = {0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}

# Bootstrap yineleme sayisi. 1000, yuzdelik aralik icin yaygin ve yeterli
# bir taban; daha fazlasi araligi anlamli olcude daraltmaz ama sureyi
# dogrusal buyutur.
DEFAULT_RESAMPLES = 1000

# Bu sayinin altinda guven araligi metrigin kendisinden genis olur ve
# karsilastirma anlamsizlasir. Deger bir esik degil, UYARI sinriridir.
SMALL_SAMPLE_THRESHOLD = 200


def _z(level: float) -> float:
    return Z_SCORES.get(round(level, 2), Z_SCORES[DEFAULT_LEVEL])


def wilson_interval(
    successes: int, total: int, *, level: float = DEFAULT_LEVEL
) -> tuple[float, float]:
    """Bir ORAN icin Wilson skor araligi.

    Wald araligi (p +- z*se) kucuk orneklemde [0,1] disina tasar ve p=0
    veya p=1 oldugunda genisligi sifir cikar - ikisi de yanlistir. Wilson
    her iki durumda da anlamli kalir.
    """
    if total <= 0:
        return (0.0, 0.0)
    z = _z(level)
    p = successes / total
    denominator = 1 + z * z / total
    center = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    low = (center - spread) / denominator
    high = (center + spread) / denominator
    return (max(0.0, round(low, 6)), min(1.0, round(high, 6)))


def _percentile_interval(
    values: list[float], *, level: float, resamples: int
) -> tuple[float, float] | None:
    if len(values) < resamples // 2:
        # Metrik orneklerin yarisindan fazlasinda tanimsiz kaldi; aralik
        # uretmek yerine HICBIR SEY dondurulur.
        return None
    values.sort()
    tail = (1 - level) / 2
    low = values[max(0, int(tail * len(values)) - 1)]
    high = values[min(len(values) - 1, int((1 - tail) * len(values)))]
    return (round(low, 6), round(high, 6))


def bootstrap_vector(
    items: Sequence[Any],
    compute: Callable[[Sequence[Any]], dict[str, Any]],
    keys: Sequence[str],
    *,
    level: float = DEFAULT_LEVEL,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 42,
) -> dict[str, tuple[float, float] | None]:
    """Tek bir hesaplama birden cok metrik dondurdugunde kullanilir.

    `mc.asr_metrics` bir cagrida WER ve CER'in ham ve normalize
    bicimlerini birlikte uretir; `mc.retrieval_metrics` her k icin
    recall ve nDCG'yi birlikte uretir. Her metrik icin ayri bir
    fonksiyon verilseydi ayni hesap yeniden orneklem BASINA dort ya da
    yedi kez kosardi.

    Olculdu: 200 sozcelik bir ASR degerlendirmesinde ayri cagrilar 80
    saniye, tek gecis 20 saniye suruyor. Ayni sayilar, dortte bir
    maliyet.
    """
    n = len(items)
    if n < 2 or not keys:
        return dict.fromkeys(keys)
    rng = random.Random(seed)
    collected: dict[str, list[float]] = {key: [] for key in keys}
    for _ in range(resamples):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        produced = compute(sample)
        for key in keys:
            value = produced.get(key)
            if (
                isinstance(value, int | float)
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                collected[key].append(float(value))
    return {
        key: _percentile_interval(values, level=level, resamples=resamples)
        for key, values in collected.items()
    }


def bootstrap_many(
    items: Sequence[Any],
    metrics: dict[str, Callable[[Sequence[Any]], float | None]],
    *,
    level: float = DEFAULT_LEVEL,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 42,
) -> dict[str, tuple[float, float] | None]:
    """Birden cok metrigi AYNI yeniden orneklemeler uzerinde hesaplar.

    Her metrik icin ayri ayri `bootstrap_ci` cagirmak iki sey maliyete
    girer: yeniden ornekleme N kez tekrarlanir ve her metrik BASKA
    orneklemleri gorur. Ikincisi daha onemli - ayni rapordaki iki aralik
    farkli evrenlerden gelmis olur ve birlikte yorumlanamaz.

    Metrikler AYRI hesaplar oldugunda buras; tek bir hesap birden cok
    metrik dondurdugunde `bootstrap_vector` kullanilir.
    """

    def compute(sample: Sequence[Any]) -> dict[str, Any]:
        return {key: metric(sample) for key, metric in metrics.items()}

    return bootstrap_vector(
        items, compute, list(metrics), level=level, resamples=resamples, seed=seed
    )


def bootstrap_ci(
    items: Sequence[Any],
    metric: Callable[[Sequence[Any]], float | None],
    *,
    level: float = DEFAULT_LEVEL,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Herhangi bir metrik icin yuzdelikli bootstrap araligi.

    `items` tahmin kayitlari, `metric` bunlardan tek bir sayi ureten
    fonksiyondur. Ornekler YERINE KOYARAK secilir; metrik her yinelemede
    bastan hesaplanir.

    Seed sabittir: ayni tahminler ayni araligi verir. Aksi halde iki kez
    bakilan bir rapor iki farkli aralik gosterir ve guven vermez.
    """
    return bootstrap_many(items, {"_": metric}, level=level, resamples=resamples, seed=seed)["_"]


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    level: float = DEFAULT_LEVEL,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Ornek BASINA puanlarin ortalamasi icin bootstrap araligi.

    `exact_match` ve `rouge_l` gibi metrikler ornek basina puanlarin
    ortalamasidir. Bu durumda metrigi her yinelemede bastan hesaplamak
    gereksizdir: puanlar bir kez hesaplanir, yeniden ornekleme onlarin
    uzerinde yapilir. Sonuc MATEMATIKSEL OLARAK AYNIDIR, maliyet ise
    ROUGE-L'in kuadratik LCS'i yerine toplama islemidir.

    Ortalama olmayan metriklerde (WER gibi; toplam duzenleme mesafesi
    bolu toplam kelime) bu kestirme YANLIS olur - onlar `bootstrap_many`
    ile tam yeniden hesaplanir.
    """
    n = len(values)
    if n < 2:
        return None
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    return _percentile_interval(means, level=level, resamples=resamples)


def minimum_detectable_difference(
    total: int, *, baseline: float = 0.85, level: float = DEFAULT_LEVEL, power: float = 0.80
) -> float | None:
    """Bu ornek sayisiyla ayirt edilebilen EN KUCUK fark.

    Iki oranin karsilastirilmasi icin standart guc hesabi. Donen deger,
    "bu gold set ile ancak su buyuklukte bir fark anlamli sayilabilir"
    demektir; daha kucuk farklar gurultuden ayrilamaz.
    """
    if total < 2:
        return None
    z_alpha = _z(level)
    # Guc icin tek tarafli z: 0.80 -> 0.8416
    z_beta = {0.80: 0.8416, 0.90: 1.2816}.get(round(power, 2), 0.8416)
    variance = baseline * (1 - baseline)
    if variance <= 0:
        return None
    difference = (z_alpha + z_beta) * math.sqrt(2 * variance / total)
    return round(min(1.0, difference), 4)


# [0, 1] araliginda tanimli metrikler. Bootstrap araligi olcegin SINIRINDA
# (0 ya da 1) tek noktaya coktugunde bunlar icin Wilson sinir araligi
# kullanilabilir; araligi tanimsiz (WER gibi) metrikler yalnizca isaretlenir.
UNIT_INTERVAL_KEYS = frozenset(
    {
        "accuracy",
        "f1_macro",
        "f1_micro",
        "f1_weighted",
        "roc_auc",
        "pr_auc",
        "exact_match",
        "rouge_l",
        "exact_match_normalized",
        "rouge_l_normalized",
        "mrr",
        "brier_score",
        "expected_calibration_error",
    }
)
UNIT_INTERVAL_PREFIXES = ("recall@", "ndcg@", "hit_rate@", "precision@")

METHOD_WILSON_BOUNDARY = "wilson_boundary"

_BOUNDARY_EPS = 1e-9


def _unit_interval(key: str) -> bool:
    return key in UNIT_INTERVAL_KEYS or key.startswith(UNIT_INTERVAL_PREFIXES)


def repair_degenerate(
    intervals: dict[str, tuple[float, float] | None],
    *,
    sample_count: int,
    level: float = DEFAULT_LEVEL,
) -> tuple[dict[str, tuple[float, float] | None], dict[str, str], dict[str, str]]:
    """Tek noktaya COKMUS araliklari bulur ve olanaklisi varsa onarir.

    Kusursuz bir sonucta (F1 = 1.0) her yeniden orneklem de 1.0 verir ve
    yuzdelikli aralik [1.0, 1.0] olur. Bu "belirsizlik sifir" demektir;
    oysa 75 ornekte olculmus bir 1.0'in gercek araligi genistir. Ayni
    raporda accuracy'nin Wilson araligi [0.951, 1.0] iken F1'in [1, 1]
    gorunmesi asiri kesinlik iddiasiydi.

    Doner: (yeni araliklar, yontem degisiklikleri, cokme notlari).
    [0, 1] metriklerinde deger sinirdaysa Wilson sinir araligi (n =
    `sample_count`) konur ve yontem `wilson_boundary` yazilir. Diger
    cokmeler degistirilmez ama NOTLA isaretlenir; sessiz kalmaz.
    """
    repaired = dict(intervals)
    method_overrides: dict[str, str] = {}
    notes: dict[str, str] = {}
    for key, interval in intervals.items():
        if interval is None:
            continue
        low, high = interval
        if high - low > _BOUNDARY_EPS:
            continue
        at_top = low >= 1.0 - _BOUNDARY_EPS
        at_bottom = high <= _BOUNDARY_EPS
        if _unit_interval(key) and sample_count > 0 and (at_top or at_bottom):
            successes = sample_count if at_top else 0
            repaired[key] = wilson_interval(successes, sample_count, level=level)
            method_overrides[key] = METHOD_WILSON_BOUNDARY
            notes[key] = (
                "Bootstrap araligi tek noktaya coktu (tum yeniden orneklemler ayni degeri "
                f"verdi). Deger olcegin sinirinda oldugu icin n={sample_count} ile Wilson "
                "sinir araligi kullanildi; gercek belirsizlik sifir DEGILDIR."
            )
        else:
            notes[key] = (
                "Bootstrap araligi tek noktaya coktu; bu, belirsizligin sifir oldugu "
                "anlamina GELMEZ (az ya da ozdes ornek). Araligi kesinlik olarak okumayin."
            )
    return repaired, method_overrides, notes


def summarize(
    *,
    sample_count: int,
    intervals: dict[str, tuple[float, float] | None],
    level: float = DEFAULT_LEVEL,
    method: str = "bootstrap",
    methods: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Rapora eklenecek belirsizlik blogu.

    `method` blogun genel yontemi, `methods` ise METRIK BASINA yontemdir.
    Ikisi ayri cunku tek bir raporda iki yontem bir arada bulunur:
    `accuracy` bir orandir ve Wilson ile hesaplanir, `f1_macro` oran
    degildir ve bootstrap ister. "wilson+bootstrap" yazan tek bir alan,
    hangi sayinin hangisiyle uretildigini SOYLEMEZ.

    Tek noktaya cokmus araliklar `repair_degenerate` ile onarilir ya da
    isaretlenir (`degenerate_intervals`).
    """
    detectable = minimum_detectable_difference(sample_count, level=level)
    intervals, overrides, degenerate = repair_degenerate(
        intervals, sample_count=sample_count, level=level
    )
    resolved = {
        key: overrides.get(key) or (methods or {}).get(key, method)
        for key, value in intervals.items()
        if value is not None
    }
    return {
        "level": level,
        "method": method,
        "methods": resolved,
        "sample_count": sample_count,
        "intervals": {k: list(v) for k, v in intervals.items() if v is not None},
        "degenerate_intervals": degenerate,
        # Kucuk gold set bir hata degil; ama karsilastirma yapilacaksa
        # kullanicinin bunu BILMESI gerekir.
        "underpowered": sample_count < SMALL_SAMPLE_THRESHOLD,
        "minimum_detectable_difference": detectable,
    }
