"""Dataset modality follows from the format (a tabular dataset is not stored as `text`)."""

from __future__ import annotations

import uuid

import pytest
from app.models.enums import DatasetFormat, Modality
from app.schemas.dataset import DatasetCreate, RemoteImportRequest, implied_modality
from pydantic import ValidationError


def _create(**fields: object) -> DatasetCreate:
    return DatasetCreate.model_validate(
        {"project_id": uuid.uuid4(), "name": "d", "task_type": "tabular-classification", **fields}
    )


@pytest.mark.parametrize(
    ("dataset_format", "modality"),
    [
        ("tabular", "tabular"),
        ("image-classification", "image"),
        ("asr-manifest", "audio"),
        ("instruction", "text"),
    ],
)
def test_an_omitted_modality_comes_from_the_format(dataset_format: str, modality: str) -> None:
    """A client sending no modality stored a tabular dataset as `text`; it could not be trained."""
    assert _create(dataset_format=dataset_format).modality == modality


def test_the_default_text_modality_is_corrected_by_the_format() -> None:
    """The old UI sent `text` for Kaggle tabular data; the record could not be trained."""
    assert _create(dataset_format="tabular", modality="text").modality == "tabular"
    assert _create(dataset_format="image-classification", modality="text").modality == "image"


def test_an_explicit_modality_that_contradicts_the_format_is_refused() -> None:
    with pytest.raises(ValidationError, match="tabular"):
        _create(dataset_format="tabular", modality="image")
    with pytest.raises(ValidationError, match="audio modality"):
        _create(dataset_format="instruction", modality="audio")
    with pytest.raises(ValidationError, match="audio format"):
        _create(dataset_format="asr-manifest", modality="text")


def test_the_import_request_follows_the_same_rule() -> None:
    request = RemoteImportRequest.model_validate(
        {
            "project_id": uuid.uuid4(),
            "name": "titanic",
            "source_type": "kaggle",
            "source_ref": "heptapod/titanic",
            "dataset_format": "tabular",
            "task_type": "tabular-classification",
        }
    )
    assert request.modality == Modality.TABULAR


def test_every_format_has_exactly_one_modality() -> None:
    for dataset_format in DatasetFormat:
        assert isinstance(implied_modality(dataset_format), Modality)
