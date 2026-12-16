"""Veri seti versiyonunun OLCULMUS olgulari - tek okuyucu.

Neden bu modul var
------------------
`stats_json` dogrulama hattinin urettigi bir sozluktur. Uc ayri yer onu
okuyordu ve ucu de anahtarlari ELLE yaziyordu:

    dataset_card : stats["aggregate"]["label_distribution"]   (dogru)
                   stats["leakage"]["pair_count"]             (dogru)
    model_card   : stats["label_distribution"]                (YOK)
                   stats["leakage_pairs"]                     (YOK)

Model kartinin iki okumasi da hic var olmayan anahtarlara bakiyordu.
Sonuc: sizinti tespit edilmis bir veriyle egitilen modelin kartinda
"degerlendirme sayilari iyimser olabilir" uyarisi HIC cikmiyordu.
Olculmustu, kaydedilmisti, kartta sessizce yoktu.

Bu depoda tekrar eden hata sinifi tam olarak budur: elle tutulan bir
esleme, temsil ettigi semadan sapar. Cozum sozlugu tek bir yerden
okumaktir; kartlar ve uyum dosyasi buradan okur.
"""

from __future__ import annotations

from typing import Any

from app.models.dataset import DatasetVersion


def _stats(version: DatasetVersion | None) -> dict[str, Any]:
    if version is None:
        return {}
    stats = version.stats_json or {}
    return stats if isinstance(stats, dict) else {}


def _block(version: DatasetVersion | None, key: str) -> dict[str, Any]:
    value = _stats(version).get(key)
    return value if isinstance(value, dict) else {}


def aggregate(version: DatasetVersion | None) -> dict[str, Any]:
    return _block(version, "aggregate")


def multi_label_rows(version: DatasetVersion | None) -> int:
    """Etiketi liste olan (cok etiketli) satir sayisi; 0 = tek etiketli veri."""
    stats = aggregate(version)
    if stats.get("multi_label") is not True:
        return 0
    rows = stats.get("multi_label_rows")
    # Alan eklenmeden once dogrulanmis versiyon: sayi yok ama veri cok etiketli.
    return int(rows) if isinstance(rows, int) and rows > 0 else 1


def label_distribution(version: DatasetVersion | None) -> dict[str, int]:
    raw = aggregate(version).get("label_distribution")
    if not isinstance(raw, dict):
        return {}
    return {str(k): int(v) for k, v in raw.items() if isinstance(v, int | float)}


def split_counts(version: DatasetVersion | None) -> dict[str, int]:
    raw = _block(version, "split").get("counts")
    if not isinstance(raw, dict):
        return {}
    return {str(k): int(v) for k, v in raw.items() if isinstance(v, int | float)}


def split_method(version: DatasetVersion | None) -> dict[str, Any]:
    split = _block(version, "split")
    return {
        "source": split.get("source"),
        "seed": (split.get("config") or {}).get("seed")
        if isinstance(split.get("config"), dict)
        else None,
    }


def leakage(version: DatasetVersion | None) -> dict[str, Any]:
    """Sizinti taramasinin ozeti.

    `measured` False ise tarama HIC kosmamistir. Sifir cift ile
    "taranmadi" ayni sey degildir; ikisini karistirmak, taranmamis bir
    veriye temiz damgasi vurmak olurdu.
    """
    block = _block(version, "leakage")
    if not block:
        return {"measured": False}
    pair_count = block.get("pair_count")
    return {
        "measured": isinstance(pair_count, int),
        "pair_count": pair_count if isinstance(pair_count, int) else None,
        "leaked_eval_count": block.get("leaked_eval_count"),
        "leaked_eval_ratio": block.get("leaked_eval_ratio"),
        "method": block.get("method"),
        "threshold": block.get("threshold"),
    }


def leakage_pairs(version: DatasetVersion | None) -> int:
    """Bulunan sizinti cifti; taranmadiysa 0 DEGIL, 0 donmesi yaniltir.

    Uyari uretmek icin kullanilir: yalnizca OLCULMUS ve pozitif bir
    deger uyari tetikler.
    """
    value = leakage(version).get("pair_count")
    return int(value) if isinstance(value, int) else 0


def duplicates(version: DatasetVersion | None) -> dict[str, Any]:
    return _block(version, "duplicates")


def class_balance(version: DatasetVersion | None) -> dict[str, Any]:
    """Sinif dengesi: azinlik sinifinin orani.

    Oran %5'in altindaysa accuracy yaniltici bir metrik olur; ayni esik
    degerlendirme tarafinda da kullaniliyor (`evaluation.score_classification`).
    """
    distribution = label_distribution(version)
    total = sum(distribution.values())
    if not distribution or total <= 0:
        return {"measured": False}
    minority = min(distribution.values()) / total
    return {
        "measured": True,
        "class_count": len(distribution),
        "minority_ratio": round(minority, 6),
        "imbalanced": minority < 0.05,
    }


def warnings(version: DatasetVersion | None) -> list[str]:
    raw = _stats(version).get("warnings")
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and item.get("message"):
            out.append(str(item["message"]))
    return out
