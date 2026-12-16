"""Metrik yonu, turu ve birincil metrik: tek kaynak, ortak vaka dosyasi.

Ayni vakalar `frontend/src/lib/metrics.test.ts` tarafindan da okunur; iki
taraf ayrisirsa ikisinden biri duser.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from app.services import metric_semantics as ms

CASES = json.loads(
    (Path(__file__).resolve().parents[2] / "docs/contracts/metric_semantics_cases.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize(("key", "expected"), sorted(CASES["lower_is_better"].items()))
def test_direction(key: str, expected: bool) -> None:
    assert ms.lower_is_better(key) is expected


@pytest.mark.parametrize(("key", "expected"), sorted(CASES["is_system_metric"].items()))
def test_system_metric(key: str, expected: bool) -> None:
    assert ms.is_system_metric(key) is expected


@pytest.mark.parametrize("case", CASES["primary_metric"])
def test_primary_metric(case: dict[str, Any]) -> None:
    result = ms.primary_metric(
        case["metrics"], template_key=case.get("template"), preferred=case.get("preferred")
    )
    if case["expected"] is None:
        assert result is None
    else:
        assert result is not None
        assert result["key"] == case["expected"]
        assert result["lower_is_better"] is ms.lower_is_better(case["expected"])


def test_task_type_aliases_resolve_like_templates() -> None:
    metrics = {"eval/loss": 1.0, "eval/wer_normalized": 0.4}
    assert ms.primary_metric_key(metrics, template_key="asr") == "eval/wer_normalized"


def test_no_copy_of_the_direction_rule_remains() -> None:
    """Yon kurali bes yerde ayri ayri yaziliydi ve ayrismisti (brier, fpr).

    Kopya birakilmasin: `"loss" in key` ya da `LOWER_IS_BETTER` kalibi
    yalnizca metric_semantics icinde olabilir.
    """
    root = Path(__file__).resolve().parents[1] / "app"
    offenders = []
    for path in root.rglob("*.py"):
        if path.name == "metric_semantics.py":
            continue
        text = path.read_text(encoding="utf-8")
        if '"loss" in key' in text or "LOWER_IS_BETTER" in text:
            offenders.append(str(path.relative_to(root)))
    assert offenders == []
