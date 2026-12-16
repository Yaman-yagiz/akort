"""Sunulan her algoritma GERCEKTEN kosabilmeli.

`tabular-classification` konfigurasyonu dort algoritma sunar. Uctan uca
testte ikisi duserek ortaya iki ayri sapma cikardi:

1. **Bagimlilik sapmasi.** `requirements-tabular.txt` (konteyner)
   `xgboost` tasiyordu, `requirements-host-mac.txt` (host process yolu)
   TASIMIYORDU. `algorithm="xgboost"` on-ucusu geciyor, egitim
   `ModuleNotFoundError` ile dusuyor ve import HATASI oldugu icin
   HICBIR LOG SATIRI yazilmiyordu.

2. **Unutulmus kardes kural.** `logistic_regression` +
   `categorical_encoding="native"` reddediliyordu ama ayni algoritmanin
   `missing_strategy="native"` ile duracagi GORULMEMISTI. On-ucus
   geciyor, egitim ortasinda `ValueError: Input X contains NaN` geliyordu.
   "native" iki alanda da "algoritma kendisi halletsin" demek; bunu
   yalnizca LightGBM ve XGBoost yapabiliyor.
"""

from __future__ import annotations

import pathlib

import pytest
from app.templates.tabular_classification import TabularClassificationConfig

REPO = pathlib.Path(__file__).parents[2]
ALGORITHMS = ("lightgbm", "xgboost", "random_forest", "logistic_regression")


def test_the_config_offers_exactly_the_algorithms_we_test() -> None:
    field = TabularClassificationConfig.model_fields["algorithm"]
    offered = set(field.annotation.__args__)  # type: ignore[union-attr]
    assert offered == set(ALGORITHMS)


# --- Bagimlilik sapmasi ----------------------------------------------------


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_offered_algorithm_has_its_dependency_on_both_paths(algorithm: str) -> None:
    """Konteyner listesi ile host listesi AYNI algoritmalari desteklemeli.

    Ikisi ayrildiginda kullanici arayuzde secebildigi bir degeri secer
    ve egitim import hatasiyla duser.
    """
    package = {
        "lightgbm": "lightgbm",
        "xgboost": "xgboost",
        "random_forest": "scikit-learn",
        "logistic_regression": "scikit-learn",
    }[algorithm]
    container = (REPO / "training/requirements-tabular.txt").read_text()
    host = (REPO / "training/requirements-host-mac.txt").read_text()
    assert package in container, f"{algorithm} icin {package} konteyner listesinde yok"
    assert package in host, f"{algorithm} icin {package} host listesinde yok"


# --- Unutulmus kardes kural ------------------------------------------------


@pytest.mark.parametrize("algorithm", ["random_forest", "logistic_regression"])
@pytest.mark.parametrize("field", ["categorical_encoding", "missing_strategy"])
def test_native_handling_is_refused_for_sklearn_algorithms(algorithm: str, field: str) -> None:
    """Iki alan da ayni sozu verir: 'algoritma kendisi halletsin'.

    scikit-learn tarafi halledemez. Biri icin kural yazilip digeri
    unutulmamali.
    """
    with pytest.raises(ValueError) as error:
        TabularClassificationConfig(algorithm=algorithm, **{field: "native"})
    assert "yerel olarak isleyemez" in str(error.value)


@pytest.mark.parametrize("algorithm", ["lightgbm", "xgboost"])
def test_native_handling_is_allowed_for_boosting_algorithms(algorithm: str) -> None:
    config = TabularClassificationConfig(
        algorithm=algorithm, categorical_encoding="native", missing_strategy="native"
    )
    assert config.algorithm == algorithm


@pytest.mark.parametrize("algorithm", ["random_forest", "logistic_regression"])
def test_an_explicit_strategy_makes_sklearn_algorithms_usable(algorithm: str) -> None:
    """Red bir cikmaz sokak olmamali: dogru secimle gecmeli."""
    config = TabularClassificationConfig(
        algorithm=algorithm, categorical_encoding="one_hot", missing_strategy="median"
    )
    assert config.missing_strategy == "median"
