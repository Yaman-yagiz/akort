"""Deterministic split and `split_hash` (Section 6.5).

Splits are computed and saved ONCE when a `DatasetVersion` is created;
they are not recomputed on every run. For two runs to be comparable,
`content_hash` and `split_hash` must be equal.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

SPLIT_NAMES = ("train", "validation", "test")


@dataclass(slots=True)
class SplitConfig:
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 42
    # To preserve class balance (only for formats that carry a label).
    stratify_by: str | None = None
    # Keep samples of the same group (e.g. same speaker) in the same split.
    group_by: str | None = None

    def validate(self) -> None:
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError("The split ratios must add up to 1.0.")
        for name, value in (
            ("train_ratio", self.train_ratio),
            ("validation_ratio", self.validation_ratio),
            ("test_ratio", self.test_ratio),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")
        if self.train_ratio <= 0:
            raise ValueError("train_ratio must be greater than zero.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
            "seed": self.seed,
            "stratify_by": self.stratify_by,
            "group_by": self.group_by,
        }


def row_key(row: dict[str, Any]) -> str:
    """Stable content-based key of a row.

    Even if the row order changes, the same row gets the same key; this makes
    split assignments reproducible.
    """

    payload = {k: v for k, v in row.items() if not k.startswith("__")}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _bucket(key: str, seed: int) -> float:
    """Produces a stable number in the range [0,1)."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


# Extra fields the validator leaves outside the schema are kept under this key
# (see `dataset_validation.attach_metadata`).
META_KEY = "__meta__"


def _has_field(row: dict[str, Any], field: str) -> bool:
    meta = row.get(META_KEY)
    return field in row or (isinstance(meta, dict) and field in meta)


def split_field_value(row: dict[str, Any], field: str, default: Any = "") -> Any:
    """Value of the split field: the schema field first, then extra (meta) fields."""
    if field in row:
        return row[field]
    meta = row.get(META_KEY)
    if isinstance(meta, dict) and field in meta:
        return meta[field]
    return default


def _field_names(row: dict[str, Any]) -> set[str]:
    names = {k for k in row if not k.startswith("__")}
    meta = row.get(META_KEY)
    if isinstance(meta, dict):
        names.update(meta)
    return names


def assert_split_field_exists(rows: list[dict[str, Any]], field: str | None, option: str) -> None:
    """Does the split field REALLY exist in the data?

    If not, `row.get(field, "")` silently falls back to the default and the
    result is wrong but looks ERROR-FREE:

      - a wrong `group_by`: every row falls into the same empty group, ALL data
        goes to one split (120 / 0 / 0) and the user does not notice;
      - a wrong `stratify_by`: stratification is silently disabled, the split
        becomes a plain hash split and is believed to be "stratified".

    A typo changes the MEANING of the split; it must not stay
    silent.
    """
    if not field or not rows:
        return
    if any(_has_field(row, field) for row in rows):
        return
    available = sorted({name for row in rows[:50] for name in _field_names(row)})
    raise ValueError(
        f"'{option}={field}' was not found in the data. Available fields: "
        f"{', '.join(available) or 'none'}"
    )


def assign_splits(
    rows: list[dict[str, Any]], config: SplitConfig
) -> tuple[list[str], dict[str, Any]]:
    """Returns the split name for each row (at the same index as the row order).

    The assignment is stable: same content + same seed => same split.
    """

    config.validate()
    assert_split_field_exists(rows, config.group_by, "group_by")
    assert_split_field_exists(rows, config.stratify_by, "stratify_by")
    keys = [row_key(row) for row in rows]

    if config.group_by:
        # Same group to the same split: the bucket of the group key is used.
        group_values = [str(split_field_value(row, config.group_by)) for row in rows]
        buckets = [_bucket(f"group:{g}", config.seed) for g in group_values]
    elif config.stratify_by:
        # Stratified: sort each class separately, cut by ratio.
        return _assign_stratified(rows, keys, config)
    else:
        buckets = [_bucket(k, config.seed) for k in keys]

    train_cut = config.train_ratio
    val_cut = config.train_ratio + config.validation_ratio
    assignments = [
        "train" if b < train_cut else ("validation" if b < val_cut else "test") for b in buckets
    ]
    return assignments, _summarize(assignments, config)


def _assign_stratified(
    rows: list[dict[str, Any]], keys: list[str], config: SplitConfig
) -> tuple[list[str], dict[str, Any]]:
    assert config.stratify_by is not None
    by_class: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        label = str(split_field_value(row, config.stratify_by, "__none__"))
        by_class.setdefault(label, []).append(index)

    assignments = ["train"] * len(rows)
    for label, indices in by_class.items():
        ordered = sorted(indices, key=lambda i: _bucket(f"{label}:{keys[i]}", config.seed))
        n = len(ordered)
        n_train = round(n * config.train_ratio)
        n_val = round(n * config.validation_ratio)
        # For small classes keep at least one sample in train.
        n_train = max(1, min(n, n_train)) if n else 0
        n_val = max(0, min(n - n_train, n_val))
        for position, index in enumerate(ordered):
            if position < n_train:
                assignments[index] = "train"
            elif position < n_train + n_val:
                assignments[index] = "validation"
            else:
                assignments[index] = "test"
    return assignments, _summarize(assignments, config)


def _summarize(assignments: list[str], config: SplitConfig | None = None) -> dict[str, Any]:
    counts = {name: assignments.count(name) for name in SPLIT_NAMES}
    total = max(1, len(assignments))
    summary: dict[str, Any] = {
        "counts": counts,
        "ratios": {k: round(v / total, 4) for k, v in counts.items()},
        "total": len(assignments),
    }
    # If a REQUESTED split stayed EMPTY this must be said. With `group_by` and
    # few groups, all groups may fall on the same side, and the result is a
    # dataset that looks "ready" but CANNOT BE EVALUATED. When evaluation does
    # not run, the checkpoint has no metrics, "best" is not marked and the
    # model version is created without weights - this gap starts a chain
    # running downward.
    if config is not None:
        istenen = {
            "train": config.train_ratio,
            "validation": config.validation_ratio,
            "test": config.test_ratio,
        }
        summary["empty_requested_splits"] = [
            name for name, ratio in istenen.items() if ratio > 0 and counts[name] == 0
        ]
    return summary


def compute_split_hash(
    rows: list[dict[str, Any]], assignments: list[str], config: SplitConfig
) -> str:
    """Deterministic hash of the split assignments."""
    pairs = sorted((row_key(row), split) for row, split in zip(rows, assignments, strict=True))
    hasher = hashlib.sha256()
    hasher.update(json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":")).encode())
    for key, split in pairs:
        hasher.update(f"{key}:{split}".encode())
    return hasher.hexdigest()


def compute_content_hash(rows: list[dict[str, Any]]) -> str:
    """Hash based on data content, independent of row order."""
    keys = sorted(row_key(row) for row in rows)
    hasher = hashlib.sha256()
    for key in keys:
        hasher.update(key.encode())
    return hasher.hexdigest()
