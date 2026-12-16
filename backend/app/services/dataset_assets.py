"""Manifest ile yuklenen medya dosyalarinin capraz kontrolu (B10).

Uctan uca testte yasandi: 6 satirlik bir manifest ve 5 gorselle
olusturulan versiyon `ready` oldu. Eksik gorsel egitimin ORTASINDA,
5/10. adimda `FileNotFoundError` olarak cikti ve kosu dustu.

Platformun kendi ilkesi bunun tersini soyluyor: "OOM'u uc saat sonra
degil TIKLAMA ANINDA ogrenmek." Bir dosyanin var olup olmadigi,
GPU'ya hic dokunmadan bilinebilir; bunun icin egitim baslatmak gerekmez.

Kontrol iki yonlu calisir ve iki yonun agirligi FARKLIDIR:

- Manifest'in isteyip de bulunmayan dosyasi: HATA. O satir egitilemez.
- Yuklenip hicbir satirin istemedigi dosya: UYARI. Zarar vermez ama
  ya yanlis dosya yuklenmistir ya da manifest eksiktir; ikisi de
  kullanicinin bilmesi gereken seylerdir.
"""

from __future__ import annotations

from typing import Any

from app.models.enums import DatasetFormat

# Format -> manifest satirindaki medya yolu alani. Medya kullanmayan
# formatlar `None` ile ACIKCA isaretlenir: listede olmamak bir karar
# degil, bir unutmadir.
ASSET_PATH_FIELD: dict[DatasetFormat, str | None] = {
    DatasetFormat.TEXT_CLASSIFICATION: None,
    DatasetFormat.TOKEN_CLASSIFICATION: None,
    DatasetFormat.INSTRUCTION: None,
    DatasetFormat.MESSAGES: None,
    DatasetFormat.SHAREGPT: None,
    DatasetFormat.PREFERENCE: None,
    DatasetFormat.RAW_TEXT: None,
    DatasetFormat.EMBEDDING_TRIPLET: None,
    DatasetFormat.RERANK_PAIR: None,
    DatasetFormat.TABULAR: None,
    DatasetFormat.ASR_MANIFEST: "audio_path",
    DatasetFormat.AUDIO_CLASSIFICATION: "audio_path",
    DatasetFormat.IMAGE_CLASSIFICATION: "image_path",
}

# Raporda tek tek listelenecek en fazla dosya adi. Binlerce eksik
# dosyada hata mesajini okunmaz kilmamak icin; sayi her zaman tam verilir.
MAX_LISTED = 20


def asset_field_for(dataset_format: DatasetFormat) -> str | None:
    return ASSET_PATH_FIELD.get(dataset_format)


def cross_check(
    *,
    dataset_format: DatasetFormat,
    rows: list[dict[str, Any]],
    asset_names: set[str],
) -> dict[str, Any]:
    """Manifest satirlari ile yuklenen varlik dosyalarini karsilastirir.

    `asset_names`: yuklenen varlik dosyalarinin adlari. Egitim calisma
    alaninda dosyalar duz olarak `data/` altina yazilir (bkz.
    `workers/runner._prepare_workspace`), bu yuzden manifest'teki
    `alt/dizin/ses.wav` yolunun SON PARCASI ile eslesir. Karsilastirma
    ayni kurali kullanmak zorundadir; aksi halde kontrol gecerken
    egitim yine duserdi.
    """
    field = asset_field_for(dataset_format)
    if field is None:
        return {"checked": False}

    referenced: set[str] = set()
    missing: list[dict[str, Any]] = []
    for row in rows:
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        name = value.rsplit("/", 1)[-1]
        referenced.add(name)
        if name not in asset_names:
            missing.append({"line": int(row.get("__line__", 0)), field: value})

    unused = sorted(asset_names - referenced)
    return {
        "checked": True,
        "field": field,
        "referenced_count": len(referenced),
        "asset_count": len(asset_names),
        "missing": missing,
        "missing_count": len(missing),
        "unused": unused[:MAX_LISTED],
        "unused_count": len(unused),
    }


def missing_errors(result: dict[str, Any], dataset_format: DatasetFormat) -> list[dict[str, Any]]:
    """Eksik dosyalari dogrulama hatasi bicimine cevirir."""
    if not result.get("checked") or not result.get("missing"):
        return []
    field = str(result["field"])
    return [
        {
            "line": int(entry.get("line", 0)),
            "code": "asset_not_found",
            "message": (
                f"Manifest'te gecen dosya yuklenmemis: {entry[field]}. "
                f"Toplam {result['missing_count']} eksik dosya var "
                f"({result['asset_count']} dosya yuklendi). Eksik dosyalari "
                "yukleyin veya bu satirlari manifest'ten cikarin."
            ),
        }
        for entry in result["missing"][:MAX_LISTED]
    ]


def unused_warning(result: dict[str, Any]) -> dict[str, Any] | None:
    """Hicbir satirin istemedigi dosyalar icin uyari."""
    if not result.get("checked") or not result.get("unused_count"):
        return None
    return {
        "code": "unused_assets",
        "message": (
            f"{result['unused_count']} dosya yuklendi ama manifest'te hicbir satir "
            "onlari istemiyor. Egitim bu dosyalari kullanmayacak."
        ),
        "detail": {"examples": result["unused"], "count": result["unused_count"]},
    }
