"""Metrik serilerinin sekil koruyan seyreltilmesi (min/max kovalari).

Neden: 20.000 adimlik bir kosuda 10 metrik anahtari 200.000 nokta eder.
Ekran bunun hepsini cizemez (grafik ~1000 piksel genisliginde); eskiden uc
tum noktalari ORM nesnesi olarak yukluyor (1,7 sn olay dongusu) ve 20 MB
JSON gonderiyordu.

Kural: seri esit sayida noktadan olusan kovalara bolunur; her kovadan en
kucuk ve en buyuk deger (adim sirasiyla) alinir. Ilk ve son nokta HER ZAMAN
korunur. Boylece:

- serinin tepe/dip noktalari (kayip patlamasi, NaN'a gitmeden onceki sivri)
  kaybolmaz - ortalama alan ya da her k'inci noktayi alan seyreltme bunlari
  silerdi;
- son deger (canli kosuda "su an nerede") her zaman gorunur;
- ciktinin boyu `max_points`'i asmaz.

Ayni fonksiyon hem okuma ucunda (istenen nokta sayisina) hem de kayitta
(kosu basina satir siniri, bkz. `events.compact_run_metrics`) kullanilir.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")

# Okuma ucu varsayilani: tipik bir grafik genisligi icin fazlasiyla yeterli.
DEFAULT_MAX_POINTS = 1000
MAX_POINTS_LIMIT = 10_000
MIN_POINTS = 4


def downsample_minmax(points: Sequence[T], max_points: int, value: Callable[[T], float]) -> list[T]:
    """`points` (adima gore sirali) en fazla `max_points` noktaya indirilir.

    Kova basina en fazla iki nokta (en kucuk, en buyuk) doner; ikisi ayni
    noktaysa bir tane. Esitlikte ilk gorulen secilir (kararli, siraya bagli
    degil). `max_points < 4` ise 4 kabul edilir: ilk, son ve bir kovanin
    min/max'i sekli tasimak icin gereken en az noktadir.
    """
    count = len(points)
    limit = max(MIN_POINTS, int(max_points))
    if count <= limit:
        return list(points)

    buckets = (limit - 2) // 2
    interior = count - 2
    out: list[T] = [points[0]]
    for bucket in range(buckets):
        start = 1 + (bucket * interior) // buckets
        end = 1 + ((bucket + 1) * interior) // buckets
        if start >= end:
            continue
        low = high = start
        low_value = high_value = value(points[start])
        for index in range(start + 1, end):
            current = value(points[index])
            if current < low_value:
                low, low_value = index, current
            elif current > high_value:
                high, high_value = index, current
        if low == high:
            out.append(points[low])
        else:
            first, second = (low, high) if low < high else (high, low)
            out.append(points[first])
            out.append(points[second])
    out.append(points[-1])
    return out


def split_budget(counts: dict[str, int], total: int, floor: int) -> dict[str, int]:
    """Toplam nokta butcesini anahtarlara paylastirir (su doldurma).

    Az noktali anahtarlar (degerlendirme metrikleri: birkac nokta) tamamen
    korunur; kalan butce cok noktali anahtarlar arasinda esit bolunur. Her
    anahtar en az `floor` nokta alir.
    """
    budget: dict[str, int] = {}
    remaining = total
    ordered = sorted(counts.items(), key=lambda item: item[1])
    for index, (key, count) in enumerate(ordered):
        share = max(floor, remaining // max(1, len(ordered) - index))
        keep = min(count, share)
        budget[key] = keep
        remaining = max(0, remaining - keep)
    return budget
