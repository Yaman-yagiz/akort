"""Split alanlari veride GERCEKTEN olmali; bos bolum sessiz kalmamali.

Uctan uca testte iki sessiz kusur cikti:

1. `group_by` ve `stratify_by` alanin var olup olmadigini KONTROL
   ETMIYORDU. `row.get(field, "")` varsayilana dusuyor ve sonuc yanlis
   ama HATASIZ goruynuyordu:
     - hatali `group_by`  -> her satir ayni bos gruba duser, tum veri
       tek bolume gider (120 / 0 / 0),
     - hatali `stratify_by` -> tabakalama sessizce devre disi kalir,
       bolunme siradan hash bolunmesine doner ama "tabakali" sanilir.

2. Istenen bir bolum BOS kalsa bile versiyon `ready` oluyordu. Boyle bir
   veri setiyle egitim kosar ama DEGERLENDIRILEMEZ - ve degerlendirme
   kosmayinca checkpoint metriksiz kalir, "en iyi" isaretlenmez, model
   versiyonu agirliksiz olusur. Sessiz bir bosluk asagi dogru bir zincir
   baslatiyordu.
"""

from __future__ import annotations

import pytest
from app.services.dataset_split import SplitConfig, assert_split_field_exists, assign_splits

ROWS = [{"text": f"ornek {i}", "label": ["a", "b"][i % 2], "grup": f"g{i % 8}"} for i in range(80)]


def _config(**kw) -> SplitConfig:
    base = {"train_ratio": 0.7, "validation_ratio": 0.15, "test_ratio": 0.15, "seed": 3}
    base.update(kw)
    return SplitConfig(**base)


# --- Alan var mi -----------------------------------------------------------


@pytest.mark.parametrize("option", ["group_by", "stratify_by"])
def test_a_missing_split_field_is_refused(option: str) -> None:
    """Yazim hatasi bolunmenin ANLAMINI degistirir; sessiz kalmamali."""
    with pytest.raises(ValueError) as error:
        assign_splits(ROWS, _config(**{option: "yok_boyle_alan"}))
    assert "bulunamadi" in str(error.value)


@pytest.mark.parametrize("option", ["group_by", "stratify_by"])
def test_the_refusal_lists_the_fields_that_do_exist(option: str) -> None:
    """Kullanici dogru adi tahmin etmek zorunda kalmamali."""
    with pytest.raises(ValueError) as error:
        assign_splits(ROWS, _config(**{option: "yok_boyle_alan"}))
    message = str(error.value)
    assert "text" in message and "label" in message


@pytest.mark.parametrize("option,field", [("group_by", "grup"), ("stratify_by", "label")])
def test_an_existing_field_is_accepted(option: str, field: str) -> None:
    assignments, _ = assign_splits(ROWS, _config(**{option: field}))
    assert len(assignments) == len(ROWS)


def test_no_field_at_all_still_works() -> None:
    _assignments, summary = assign_splits(ROWS, _config())
    assert summary["total"] == len(ROWS)


def test_an_empty_dataset_does_not_trip_the_check() -> None:
    assert assert_split_field_exists([], "grup", "group_by") is None


# --- Bos bolum -------------------------------------------------------------


def test_an_empty_requested_split_is_reported() -> None:
    """Tek gruplu `group_by` her seyi TEK bolume atar.

    Hangi bolume dustugu seed'e baglidir ve onemli degil; onemli olan
    diger ikisinin bos kaldiginin SOYLENMESI. Bu veri setiyle ya egitim
    ya da degerlendirme imkansizdir.
    """
    rows = [{"text": f"ornek {i}", "label": "a", "grup": "tek"} for i in range(40)]
    assignments, summary = assign_splits(rows, _config(group_by="grup"))
    assert len(set(assignments)) == 1, "tek grup tek bolume gitmeli"
    assert len(summary["empty_requested_splits"]) == 2
    dolu = {name for name, count in summary["counts"].items() if count}
    assert dolu.isdisjoint(summary["empty_requested_splits"])


def test_a_healthy_split_reports_nothing_empty() -> None:
    _, summary = assign_splits(ROWS, _config())
    assert summary["empty_requested_splits"] == []


def test_a_split_that_was_not_requested_is_not_flagged() -> None:
    """test_ratio=0 istendiyse bos olmasi DOGRUDUR."""
    _, summary = assign_splits(ROWS, _config(train_ratio=0.9, validation_ratio=0.1, test_ratio=0.0))
    assert "test" not in summary["empty_requested_splits"]


def test_the_pipeline_turns_a_split_error_into_a_validation_error() -> None:
    """Gorevi dusurmek versiyonu `validating`de asili birakiyordu.

    Kullanici ne bir hata ne bir durum goruyordu; yalnizca worker
    logunda bir yigin izi kaliyordu.
    """
    import inspect

    from app.services import dataset_pipeline

    source = inspect.getsource(dataset_pipeline)
    assert "except ValueError as error:" in source
    assert "split_config_invalid" in source
