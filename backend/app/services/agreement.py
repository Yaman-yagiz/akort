"""Uyum olcumu: ham eslesme ve Cohen kappa (yargic ile insan).

Neden bu modul var
------------------
Platform yargic icin DETERMINIZM olcuyordu: ayni cevap iki kez
puanlandiginda ayni sayi cikiyor mu. Olculdu, tuttu (ayni ortalama uc
kosuda birebir: 1.2692). Bu iyi bir sinyal ama YETERLI DEGIL.

21 yargic, 9 saglayici, 3 kiyas kumesi ve yaklasik 541.000 yargi
uzerinde yapilan sistematik calisma (arXiv 2606.19544) su uc seyi
gosteriyor:

1. Tam-eslesme ile Cohen kappa arasinda **33-41 puanlik** sisme var.
   Tam-eslesme, yargicin ayirt etme gucunu oldugundan IYI gosteriyor -
   cunku iki taraf rastgele de ayni cevabi verebilir ve tam-eslesme
   bunu ayiramaz.

2. Yargic siralamalari kiyas kumesine gore **14 siraya kadar** kayiyor.

3. **Tekrar-testi guvenilirligi >0.95 olan iki uretim yargicinda, ciddi
   pozisyon yanliligi (>0.10) ayni anda bulunuyor.**

Ucuncu madde dogrudan bu platformu ilgilendiriyor: bizim olctugumuz sey
TAM OLARAK tekrar-testi guvenilirligidir. Yani bugun "guvenilir"
dedigimiz bir yargic pozisyon yanlisi olabilir ve bunu goremiyoruz.

Kappa neyi duzeltir
-------------------
Ham eslesme, iki tarafin RASTGELE de ayni cevabi verebilecegini yok
sayar. Iki etiketli bir iste korb korune tahmin bile %50 eslesme verir;
etiket dagilimi dengesizse daha da fazlasini. Kappa, sansa dusen
eslesmeyi paydadan cikarir:

    kappa = (gozlenen - sansa dusen) / (1 - sansa dusen)

Sifir "sanstan iyi degil", 1 "tam uyum", negatif "sanstan KOTU"
demektir. Son durum bir hata degil, anlamli bir bulgudur: sistematik
olarak ters yargiliyor demektir.

Esikler
-------
Literaturde pratik esik yaklasik 0.6, kritik alanlarda 0.85. Ve
onemli bir tersine okuma: **insanlar birbirleriyle ~0.7'ye
ulasamiyorsa sorun rubriktedir, otomasyonda degil.** Bu yuzden
insan-insan uyumu da ayri olculur.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

# Literaturdeki pratik esikler. Bunlar bir kapi DEGIL, yorumlama
# cercevesidir: esigi gecen bir yargic "dogru" olmaz, esigin altinda
# kalan bir yargicin sayisi ise karsilastirmada kullanilmamalidir.
KAPPA_POOR = 0.20
KAPPA_FAIR = 0.40
KAPPA_MODERATE = 0.60
KAPPA_STRONG = 0.80

# Otomasyonun insan yerine gecebilmesi icin aranan taban.
KAPPA_PRACTICAL_FLOOR = 0.60
# Kritik alanlarda (saglik, guvenlik) aranan taban.
KAPPA_CRITICAL_FLOOR = 0.85
# Insanlar birbirleriyle bunun altindaysa sorun rubriktedir.
HUMAN_RUBRIC_FLOOR = 0.70

# Bu sayinin altinda kappa'nin kendisi gurultudur; hesaplanir ama
# "olculdu" sayilmaz.
MIN_ITEMS = 20


def raw_agreement(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Tam eslesme orani.

    Tek basina RAPORLANMAMALIDIR: sansa dusen eslesmeyi icerir ve
    ayirt etme gucunu oldugundan iyi gosterir. Burada yalnizca kappa
    ile arasindaki FARKI gosterebilmek icin hesaplanir.
    """
    if not a:
        return 0.0
    matches = sum(1 for x, y in zip(a, b, strict=True) if x == y)
    return round(matches / len(a), 6)


def _weight(x: Any, y: Any, scheme: str | None, categories: list[Any]) -> float:
    """Iki kategori arasindaki ANLASMAZLIK agirligi (0 = tam uyum)."""
    if x == y:
        return 0.0
    if scheme is None:
        return 1.0
    # Sirali olcekte 1 ile 2 arasindaki fark, 1 ile 5 arasindakiyle ayni
    # degildir. Agirliksiz kappa ikisini de "anlasmazlik" sayar ve
    # rubrik puanlarinda gercek uyumu oldugundan KOTU gosterir.
    try:
        index_x = categories.index(x)
        index_y = categories.index(y)
    except ValueError:
        return 1.0
    span = len(categories) - 1
    if span <= 0:
        return 0.0
    distance = abs(index_x - index_y) / span
    return distance if scheme == "linear" else distance * distance


def cohen_kappa(
    a: Sequence[Any],
    b: Sequence[Any],
    *,
    weights: str | None = None,
    categories: Sequence[Any] | None = None,
) -> float | None:
    """IKI degerlendirici arasindaki sansa gore duzeltilmis uyum.

    `weights`:
      - `None`: agirliksiz. Kategorik etiketler icin (etiket, tercih).
      - `"linear"` / `"quadratic"`: sirali olcekler icin (rubrik puani).
        Komsu puanlar arasindaki anlasmazlik, uzak puanlar
        arasindakinden daha az cezalandirilir.

    `categories` sirali olceklerde SIRAYI belirler; verilmezse gozlenen
    degerler siralanir.

    Tek bir kategori gozlendiyse kappa TANIMSIZDIR ve None doner:
    payda sifirdir. Sifir dondurmek "sanstan iyi degil" demek olurdu,
    oysa dogru ifade "hesaplanamaz"dir.
    """
    if not a or len(a) != len(b):
        return None
    total = len(a)
    if categories is None:
        observed_categories = sorted({*a, *b}, key=lambda v: (isinstance(v, str), v))
    else:
        observed_categories = list(categories)
    if len(observed_categories) < 2:
        return None

    counts_a = Counter(a)
    counts_b = Counter(b)

    observed_disagreement = (
        sum(_weight(x, y, weights, observed_categories) for x, y in zip(a, b, strict=True)) / total
    )
    expected_disagreement = sum(
        (counts_a[x] / total) * (counts_b[y] / total) * _weight(x, y, weights, observed_categories)
        for x in observed_categories
        for y in observed_categories
    )
    if expected_disagreement == 0:
        return None
    return round(1 - observed_disagreement / expected_disagreement, 6)


def interpret(kappa: float | None) -> str:
    """Kappa degerinin sozle karsiligi."""
    if kappa is None:
        return "hesaplanamadi"
    if kappa < 0:
        return "sanstan kotu"
    if kappa < KAPPA_POOR:
        return "yok denecek kadar az"
    if kappa < KAPPA_FAIR:
        return "zayif"
    if kappa < KAPPA_MODERATE:
        return "orta"
    if kappa < KAPPA_STRONG:
        return "iyi"
    return "cok iyi"


def compare(
    judge: Sequence[Any],
    human: Sequence[Any],
    *,
    weights: str | None = None,
    categories: Sequence[Any] | None = None,
    critical: bool = False,
) -> dict[str, Any]:
    """Yargic ile insan referansi arasindaki uyum raporu.

    Ham eslesme ve kappa BIRLIKTE raporlanir, aralarindaki fark da
    ayrica. Fark, tam-eslesmenin ne kadar sistiginin olcusudur;
    literaturde 33-41 puan bulunmus. Kendi verimizde ne ciktigini
    gormek, digerinin sayisina guvenmekten iyidir.
    """
    count = len(judge)
    kappa = cohen_kappa(judge, human, weights=weights, categories=categories)
    raw = raw_agreement(judge, human) if count else None
    floor = KAPPA_CRITICAL_FLOOR if critical else KAPPA_PRACTICAL_FLOOR
    return {
        "item_count": count,
        "raw_agreement": raw,
        "kappa": kappa,
        "weights": weights,
        # Tam-eslesmenin sisme miktari. Yuksekse, ham orana bakarak
        # "yargic iyi" demek YANILTICIDIR.
        "inflation": (round(raw - kappa, 6) if raw is not None and kappa is not None else None),
        "interpretation": interpret(kappa),
        "floor": floor,
        "meets_floor": bool(kappa is not None and kappa >= floor),
        # Az ornekte kappa'nin kendisi gurultudur.
        "underpowered": count < MIN_ITEMS,
        "minimum_items": MIN_ITEMS,
    }
