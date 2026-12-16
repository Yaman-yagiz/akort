"""Manifest ile medya dosyalarinin capraz kontrolu (B10).

Uctan uca testte 6 satirlik bir manifest ve 5 gorselle olusturulan
versiyon `ready` oldu. Eksik gorsel egitimin ORTASINDA, 5/10. adimda
`FileNotFoundError` olarak cikti (`qa-gorsel-vit`).

Platformun kendi ilkesi bunun tersini soyluyor: "OOM'u uc saat sonra
degil tiklama aninda ogrenmek." Bir dosyanin var olup olmadigi GPU'ya
hic dokunmadan bilinebilir.
"""

from __future__ import annotations

from app.models.enums import DatasetFormat
from app.services.dataset_assets import (
    ASSET_PATH_FIELD,
    asset_field_for,
    cross_check,
    missing_errors,
    unused_warning,
)

IMAGE = DatasetFormat.IMAGE_CLASSIFICATION


def _rows(*names: str) -> list[dict[str, object]]:
    return [
        {"image_path": name, "label": "x", "__line__": index + 1}
        for index, name in enumerate(names)
    ]


# --- Kapsam: her format bir KARAR tasimali ---------------------------------


def test_every_format_declares_whether_it_uses_assets() -> None:
    """Listede olmamak bir karar degil, bir unutmadir.

    Yeni bir medya formati eklenirse bu test duser ve gelistirici
    kontrolu bilincli olarak ele almak zorunda kalir.
    """
    missing = [str(f) for f in DatasetFormat if f not in ASSET_PATH_FIELD]
    assert not missing, f"varlik karari verilmemis format: {missing}"


def test_text_formats_are_not_checked() -> None:
    for text_format in (DatasetFormat.INSTRUCTION, DatasetFormat.TABULAR):
        assert asset_field_for(text_format) is None
        assert cross_check(dataset_format=text_format, rows=[], asset_names=set()) == {
            "checked": False
        }


def test_media_formats_name_their_field() -> None:
    assert asset_field_for(DatasetFormat.IMAGE_CLASSIFICATION) == "image_path"
    assert asset_field_for(DatasetFormat.ASR_MANIFEST) == "audio_path"
    assert asset_field_for(DatasetFormat.AUDIO_CLASSIFICATION) == "audio_path"


# --- Yasanan olay -----------------------------------------------------------


def test_the_six_rows_five_images_case_is_caught() -> None:
    """Gercek olayin birebir tekrari."""
    result = cross_check(
        dataset_format=IMAGE,
        rows=_rows("a.png", "b.png", "c.png", "d.png", "e.png", "f.png"),
        asset_names={"a.png", "b.png", "c.png", "d.png", "e.png"},
    )
    assert result["missing_count"] == 1
    assert result["missing"][0]["image_path"] == "f.png"

    errors = missing_errors(result, IMAGE)
    assert errors[0]["code"] == "asset_not_found"
    assert errors[0]["line"] == 6
    # Kullanici NE YAPACAGINI bilmeli.
    assert "yukleyin" in errors[0]["message"]


def test_a_complete_dataset_raises_nothing() -> None:
    """Regresyon kalkani: kontrol saglam veri setini reddetmemeli."""
    result = cross_check(
        dataset_format=IMAGE,
        rows=_rows("a.png", "b.png"),
        asset_names={"a.png", "b.png"},
    )
    assert result["missing_count"] == 0
    assert missing_errors(result, IMAGE) == []
    assert unused_warning(result) is None


# --- Yol esleme kurali ------------------------------------------------------


def test_paths_are_matched_by_their_last_segment() -> None:
    """Egitim calisma alaninda dosyalar duz yazilir.

    `workers/runner._prepare_workspace` her varligi `data/<filename>`
    olarak yazar; manifest'teki `gorseller/kedi.png` yolunun yalnizca
    SON PARCASI eslesir. Kontrol ayni kurali kullanmazsa gecer ama
    egitim yine duserdi - kontrol var sanilir, koruma yoktur.
    """
    result = cross_check(
        dataset_format=IMAGE,
        rows=_rows("gorseller/kedi.png", "alt/dizin/kopek.png"),
        asset_names={"kedi.png", "kopek.png"},
    )
    assert result["missing_count"] == 0


def test_a_missing_nested_file_is_still_missing() -> None:
    result = cross_check(
        dataset_format=IMAGE,
        rows=_rows("gorseller/kedi.png"),
        asset_names={"baska.png"},
    )
    assert result["missing_count"] == 1


# --- Ters yon: kullanilmayan dosyalar ---------------------------------------


def test_unused_files_are_a_warning_not_an_error() -> None:
    """Fazladan dosya egitimi durdurmaz ama sessizce gecilmez.

    Ya yanlis dosya yuklenmistir ya manifest eksiktir; ikisi de
    kullanicinin bilmesi gereken seylerdir.
    """
    result = cross_check(
        dataset_format=IMAGE,
        rows=_rows("a.png"),
        asset_names={"a.png", "fazlalik.png"},
    )
    assert result["missing_count"] == 0
    assert missing_errors(result, IMAGE) == []

    warning = unused_warning(result)
    assert warning is not None
    assert warning["code"] == "unused_assets"
    assert warning["detail"]["count"] == 1


def test_large_lists_are_truncated_but_counted_in_full() -> None:
    """Binlerce eksik dosyada mesaj okunmaz olmamali; sayi tam kalmali."""
    names = [f"img{i}.png" for i in range(500)]
    result = cross_check(dataset_format=IMAGE, rows=_rows(*names), asset_names=set())
    assert result["missing_count"] == 500
    assert len(missing_errors(result, IMAGE)) == 20
    assert "Toplam 500 eksik dosya" in missing_errors(result, IMAGE)[0]["message"]


def test_rows_without_a_path_are_left_to_the_format_validator() -> None:
    """Bos `image_path` zaten `missing_image_path` ile reddediliyor.

    Ayni satiri iki kez raporlamak, kullaniciya iki farkli sorun varmis
    gibi gosterir.
    """
    result = cross_check(
        dataset_format=IMAGE,
        rows=[{"image_path": "", "__line__": 1}, {"__line__": 2}],
        asset_names=set(),
    )
    assert result["missing_count"] == 0


def test_the_pipeline_checks_before_declaring_the_version_ready() -> None:
    """Kontrol `ready` kararindan ONCE yapilmali."""
    import inspect

    from app.services import dataset_pipeline

    source = inspect.getsource(dataset_pipeline.process_version)
    assert "dataset_assets.cross_check" in source
    assert source.index("dataset_assets.cross_check") < source.index("DatasetVersionStatus.READY")
