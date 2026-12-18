"""Every offered algorithm must REALLY be able to run.

The `tabular-classification` configuration offers four algorithms. In the
end-to-end test two of them failed and revealed two separate drifts:

1. **Dependency drift.** `requirements-tabular.txt` (container) had
   `xgboost`, `requirements-host-mac.txt` (host process path) did NOT.
   `algorithm="xgboost"` passed preflight, training failed with
   `ModuleNotFoundError` and, because it was an import ERROR, NOT A SINGLE
   LOG LINE was written.

2. **Forgotten sibling rule.** `logistic_regression` +
   `categorical_encoding="native"` was rejected, but it had NOT BEEN NOTICED
   that the same algorithm would stop with `missing_strategy="native"`.
   Preflight passed and `ValueError: Input X contains NaN` came mid-training.
   "native" means "let the algorithm handle it" in both fields; only
   LightGBM and XGBoost can do that.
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


# --- Dependency drift ------------------------------------------------------


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_offered_algorithm_has_its_dependency_on_both_paths(algorithm: str) -> None:
    """The container list and the host list must support the SAME algorithms.

    When the two diverge, the user picks a value they can select in the UI
    and training fails with an import error.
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


# --- Forgotten sibling rule ------------------------------------------------


@pytest.mark.parametrize("algorithm", ["random_forest", "logistic_regression"])
@pytest.mark.parametrize("field", ["categorical_encoding", "missing_strategy"])
def test_native_handling_is_refused_for_sklearn_algorithms(algorithm: str, field: str) -> None:
    """Both fields make the same promise: 'let the algorithm handle it'.

    The scikit-learn side cannot handle it. The rule must not be written for
    one and forgotten for the other.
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
    """A rejection must not be a dead end: the right choice must pass."""
    config = TabularClassificationConfig(
        algorithm=algorithm, categorical_encoding="one_hot", missing_strategy="median"
    )
    assert config.missing_strategy == "median"
