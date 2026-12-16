"""Checkpoint saklama politikasi testleri (Bolum 2.4)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from app.services.retention import select_survivors


@dataclass
class FakeCheckpoint:
    step: int
    metric_value: float | None = None
    metric_key: str | None = "eval/loss"
    is_best: bool = False
    is_protected: bool = False
    deleted_at: object | None = None
    id: uuid.UUID = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.id is None:
            self.id = uuid.uuid4()


def test_keeps_last_n_and_best_n() -> None:
    checkpoints = [
        FakeCheckpoint(step=100, metric_value=0.9),
        FakeCheckpoint(step=200, metric_value=0.4),  # en iyi (loss dusuk)
        FakeCheckpoint(step=300, metric_value=0.7),
        FakeCheckpoint(step=400, metric_value=0.8),
    ]
    survivors = select_survivors(checkpoints, keep_best_n=1, keep_last_n=2)
    steps = {c.step for c in checkpoints if c.id in survivors}
    assert steps == {200, 300, 400}


def test_protected_checkpoints_always_survive() -> None:
    checkpoints = [
        FakeCheckpoint(step=10, metric_value=0.9, is_protected=True),
        FakeCheckpoint(step=20, metric_value=0.5),
        FakeCheckpoint(step=30, metric_value=0.6),
    ]
    survivors = select_survivors(checkpoints, keep_best_n=1, keep_last_n=1)
    assert checkpoints[0].id in survivors


def test_higher_is_better_metric() -> None:
    checkpoints = [
        FakeCheckpoint(step=10, metric_value=0.4, metric_key="eval/f1_macro"),
        FakeCheckpoint(step=20, metric_value=0.9, metric_key="eval/f1_macro"),
        FakeCheckpoint(step=30, metric_value=0.5, metric_key="eval/f1_macro"),
    ]
    survivors = select_survivors(checkpoints, keep_best_n=1, keep_last_n=0)
    assert {c.step for c in checkpoints if c.id in survivors} == {20}


def test_deleted_checkpoints_ignored() -> None:
    checkpoints = [
        FakeCheckpoint(step=10, metric_value=0.2, deleted_at="silindi"),
        FakeCheckpoint(step=20, metric_value=0.9),
    ]
    survivors = select_survivors(checkpoints, keep_best_n=1, keep_last_n=1)
    assert checkpoints[0].id not in survivors
    assert checkpoints[1].id in survivors


def test_zero_retention_keeps_nothing_unprotected() -> None:
    checkpoints = [FakeCheckpoint(step=10, metric_value=0.5)]
    assert select_survivors(checkpoints, keep_best_n=0, keep_last_n=0) == set()
