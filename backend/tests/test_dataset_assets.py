"""Cross-check of the manifest against the media files (B10).

In the end-to-end test a version created with a 6-row manifest and 5 images
became `ready`. The missing image surfaced in the MIDDLE of training, at step
5/10, as a `FileNotFoundError` (`qa-gorsel-vit`).

The platform's own principle says the opposite: "learn about the OOM at click
time, not three hours later." Whether a file exists can be known without
touching the GPU at all.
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


# --- Coverage: every format must carry a DECISION ---------------------------


def test_every_format_declares_whether_it_uses_assets() -> None:
    """Not being on the list is not a decision, it is an omission.

    If a new media format is added this test fails and the developer has to
    handle the check deliberately.
    """
    missing = [str(f) for f in DatasetFormat if f not in ASSET_PATH_FIELD]
    assert not missing, f"format without an asset decision: {missing}"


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


# --- The incident -----------------------------------------------------------


def test_the_six_rows_five_images_case_is_caught() -> None:
    """An exact replay of the real incident."""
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
    # The user must know WHAT TO DO.
    assert "Upload the missing files" in errors[0]["message"]


def test_a_complete_dataset_raises_nothing() -> None:
    """Regression shield: the check must not reject a sound dataset."""
    result = cross_check(
        dataset_format=IMAGE,
        rows=_rows("a.png", "b.png"),
        asset_names={"a.png", "b.png"},
    )
    assert result["missing_count"] == 0
    assert missing_errors(result, IMAGE) == []
    assert unused_warning(result) is None


# --- Path matching rule -----------------------------------------------------


def test_paths_are_matched_by_their_last_segment() -> None:
    """Files are written flat in the training workspace.

    `workers/runner._prepare_workspace` writes every asset as
    `data/<filename>`; only the LAST PART of the manifest path
    `gorseller/kedi.png` matches. If the check did not use the same rule it
    would pass but training would still fail - the check is assumed to exist,
    yet there is no protection.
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


# --- Reverse direction: unused files ----------------------------------------


def test_unused_files_are_a_warning_not_an_error() -> None:
    """An extra file does not stop training but is not silently ignored.

    Either the wrong file was uploaded or the manifest is incomplete; both are
    things the user needs to know.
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
    """With thousands of missing files the message must stay readable; the count must stay exact."""
    names = [f"img{i}.png" for i in range(500)]
    result = cross_check(dataset_format=IMAGE, rows=_rows(*names), asset_names=set())
    assert result["missing_count"] == 500
    assert len(missing_errors(result, IMAGE)) == 20
    assert "500 files are missing in total" in missing_errors(result, IMAGE)[0]["message"]


def test_rows_without_a_path_are_left_to_the_format_validator() -> None:
    """An empty `image_path` is already rejected with `missing_image_path`.

    Reporting the same row twice would look to the user like two different
    problems.
    """
    result = cross_check(
        dataset_format=IMAGE,
        rows=[{"image_path": "", "__line__": 1}, {"__line__": 2}],
        asset_names=set(),
    )
    assert result["missing_count"] == 0


def test_the_pipeline_checks_before_declaring_the_version_ready() -> None:
    """The check must run BEFORE the `ready` decision."""
    import inspect

    from app.services import dataset_pipeline

    source = inspect.getsource(dataset_pipeline.process_version)
    assert "dataset_assets.cross_check" in source
    assert source.index("dataset_assets.cross_check") < source.index("DatasetVersionStatus.READY")
