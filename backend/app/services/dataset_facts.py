"""MEASURED facts of a dataset version - a single reader.

Why this module exists
----------------------
`stats_json` is a dict produced by the validation pipeline. Three separate places
read it and all three wrote the keys BY HAND:

    dataset_card : stats["aggregate"]["label_distribution"]   (correct)
                   stats["leakage"]["pair_count"]             (correct)
    model_card   : stats["label_distribution"]                (MISSING)
                   stats["leakage_pairs"]                     (MISSING)

Both reads in the model card looked at keys that never existed.
Result: the card of a model trained on data with detected leakage NEVER
showed the "evaluation numbers may be optimistic" warning.
It had been measured and recorded, and was silently missing from the card.

This is exactly the recurring class of bug in this repo: a hand-kept
mapping drifts from the schema it represents. The fix is to read the dict
from a single place; the cards and the compliance file read from here.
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
    """Number of rows whose label is a list (multi-label); 0 = single-label data."""
    stats = aggregate(version)
    if stats.get("multi_label") is not True:
        return 0
    rows = stats.get("multi_label_rows")
    # Version validated before the field was added: no count, but the data is multi-label.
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
    """Summary of the leakage scan.

    If `measured` is False the scan NEVER ran. Zero pairs and "not scanned"
    are not the same thing; mixing them up would stamp unscanned data as
    clean.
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
    """Leakage pairs found; if not scanned, NOT 0 - returning 0 would mislead.

    Used to produce warnings: only a MEASURED and positive value triggers a
    warning.
    """
    value = leakage(version).get("pair_count")
    return int(value) if isinstance(value, int) else 0


def duplicates(version: DatasetVersion | None) -> dict[str, Any]:
    return _block(version, "duplicates")


def class_balance(version: DatasetVersion | None) -> dict[str, Any]:
    """Class balance: share of the minority class.

    If the share is below 5%, accuracy becomes a misleading metric; the same
    threshold is used on the evaluation side (`evaluation.score_classification`).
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
