"""Split fields must REALLY exist in the data; an empty split must not stay silent.

The end-to-end test found two silent defects:

1. `group_by` and `stratify_by` did NOT CHECK whether the field exists.
   `row.get(field, "")` fell back to the default and the result looked wrong
   but ERROR-FREE:
     - a wrong `group_by`  -> every row falls into the same empty group, all
       data goes to one split (120 / 0 / 0),
     - a wrong `stratify_by` -> stratification is silently disabled, the
       split turns into a plain hash split but is assumed "stratified".

2. Even if a requested split stayed EMPTY, the version became `ready`.
   Training runs with such a dataset but it CANNOT BE EVALUATED - and with no
   evaluation the checkpoint has no metrics, nothing is marked "best", the
   model version is created without weights. A silent gap started a chain
   downstream.
"""

from __future__ import annotations

import pytest
from app.services.dataset_split import SplitConfig, assert_split_field_exists, assign_splits

ROWS = [{"text": f"ornek {i}", "label": ["a", "b"][i % 2], "grup": f"g{i % 8}"} for i in range(80)]


def _config(**kw) -> SplitConfig:
    base = {"train_ratio": 0.7, "validation_ratio": 0.15, "test_ratio": 0.15, "seed": 3}
    base.update(kw)
    return SplitConfig(**base)


# --- Does the field exist --------------------------------------------------


@pytest.mark.parametrize("option", ["group_by", "stratify_by"])
def test_a_missing_split_field_is_refused(option: str) -> None:
    """A typo changes the MEANING of the split; it must not stay silent."""
    with pytest.raises(ValueError) as error:
        assign_splits(ROWS, _config(**{option: "yok_boyle_alan"}))
    assert "was not found" in str(error.value)


@pytest.mark.parametrize("option", ["group_by", "stratify_by"])
def test_the_refusal_lists_the_fields_that_do_exist(option: str) -> None:
    """The user must not be forced to guess the right name."""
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


# --- Empty split -----------------------------------------------------------


def test_an_empty_requested_split_is_reported() -> None:
    """A single-group `group_by` puts everything into ONE split.

    Which split it lands in depends on the seed and does not matter; what
    matters is that the other two being empty is REPORTED. With this dataset
    either training or evaluation is impossible.
    """
    rows = [{"text": f"ornek {i}", "label": "a", "grup": "tek"} for i in range(40)]
    assignments, summary = assign_splits(rows, _config(group_by="grup"))
    assert len(set(assignments)) == 1, "a single group must go to a single split"
    assert len(summary["empty_requested_splits"]) == 2
    dolu = {name for name, count in summary["counts"].items() if count}
    assert dolu.isdisjoint(summary["empty_requested_splits"])


def test_a_healthy_split_reports_nothing_empty() -> None:
    _, summary = assign_splits(ROWS, _config())
    assert summary["empty_requested_splits"] == []


def test_a_split_that_was_not_requested_is_not_flagged() -> None:
    """If test_ratio=0 was requested, being empty is CORRECT."""
    _, summary = assign_splits(ROWS, _config(train_ratio=0.9, validation_ratio=0.1, test_ratio=0.0))
    assert "test" not in summary["empty_requested_splits"]


def test_the_pipeline_turns_a_split_error_into_a_validation_error() -> None:
    """Dropping the task left the version stuck in `validating`.

    The user saw neither an error nor a status; only a stack trace remained in
    the worker log.
    """
    import inspect

    from app.services import dataset_pipeline

    source = inspect.getsource(dataset_pipeline)
    assert "except ValueError as error:" in source
    assert "split_config_invalid" in source
