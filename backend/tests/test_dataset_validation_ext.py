"""Validator tests for the Phase 9 dataset formats.

Two questions are asked for each format: is valid data accepted, and do cases
that would SILENTLY lead to a bad result turn into warnings? The second matters
more: a dataset that is schema-valid but unlearnable produces a useless model
at the end of hours of training.
"""

from __future__ import annotations

import json

from app.models.enums import DatasetFormat
from app.services.dataset_validation import validate_content


def jsonl(rows: list[dict]) -> bytes:
    return ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode()


def warning_codes(report) -> set[str]:  # type: ignore[no-untyped-def]
    return {warning["code"] for warning in report.warnings}


# --- preference (ORPO / DPO / KTO) -----------------------------------------


def test_preference_accepts_valid_triples() -> None:
    content = jsonl(
        [
            {
                "prompt": f"Bu kod parcasindaki hatayi acikla: ornek {i}",
                "chosen": "Dongu sinirinda off-by-one hatasi var.",
                "rejected": "Kod dogru gorunuyor.",
            }
            for i in range(10)
        ]
    )
    report = validate_content(content, DatasetFormat.PREFERENCE)
    assert report.is_valid
    assert report.valid_row_count == 10


def test_preference_rejects_identical_pairs() -> None:
    """The same response cannot be both chosen and rejected: there is no signal."""
    content = jsonl(
        [{"prompt": "Yeterince uzun bir istem metni", "chosen": "ayni", "rejected": "ayni"}]
    )
    report = validate_content(content, DatasetFormat.PREFERENCE)
    assert not report.is_valid
    assert report.errors[0].code == "identical_pair"


def test_preference_detects_length_bias() -> None:
    """If the chosen response is always longer, the model learns length, not content."""
    content = jsonl(
        [
            {
                "prompt": f"Soru numarasi {i} hakkinda aciklama yaz",
                "chosen": "Ayrintili ve uzun bir yanit. " * 10,
                "rejected": "Kisa.",
            }
            for i in range(20)
        ]
    )
    report = validate_content(content, DatasetFormat.PREFERENCE)
    assert report.is_valid
    assert "length_bias" in warning_codes(report)


# --- raw-text (continued pretraining) ---------------------------------------


def test_raw_text_accepts_documents() -> None:
    content = jsonl([{"text": "Alan bilgisi iceren yeterince uzun bir belge. " * 5}] * 4)
    report = validate_content(content, DatasetFormat.RAW_TEXT)
    assert report.is_valid
    assert report.stats["approx_tokens"] > 0


def test_raw_text_rejects_fragments() -> None:
    content = jsonl([{"text": "cok kisa"}])
    report = validate_content(content, DatasetFormat.RAW_TEXT)
    assert not report.is_valid
    assert report.errors[0].code == "text_too_short"


def test_raw_text_warns_about_small_corpora() -> None:
    """Continued pretraining with little data does not produce a meaningful change."""
    content = jsonl([{"text": "Yeterince uzun bir belge metni burada yer aliyor." * 3}] * 5)
    report = validate_content(content, DatasetFormat.RAW_TEXT)
    assert "small_corpus" in warning_codes(report)


# --- token-classification (NER) --------------------------------------------


def test_token_classification_accepts_aligned_sequences() -> None:
    content = jsonl(
        [
            {
                "tokens": ["Ankara", "'", "da", "yagmur", "var"],
                "tags": ["B-LOC", "O", "O", "O", "O"],
            },
            {"tokens": ["Ayse", "geldi"], "tags": ["B-PER", "O"]},
        ]
    )
    report = validate_content(content, DatasetFormat.TOKEN_CLASSIFICATION)
    assert report.is_valid
    assert report.stats["scheme"] == "BIO"
    assert report.stats["entity_count"] == 2


def test_token_classification_rejects_length_mismatch() -> None:
    content = jsonl([{"tokens": ["a", "b", "c"], "tags": ["O", "O"]}])
    report = validate_content(content, DatasetFormat.TOKEN_CLASSIFICATION)
    assert not report.is_valid
    assert report.errors[0].code == "length_mismatch"


def test_token_classification_detects_broken_bio() -> None:
    """An 'I-' tag cannot start without a matching 'B-'."""
    content = jsonl(
        [
            {"tokens": ["Kadikoy", "Istanbul"], "tags": ["I-LOC", "B-LOC"]},
            {"tokens": ["Ali"], "tags": ["B-PER"]},
        ]
    )
    report = validate_content(content, DatasetFormat.TOKEN_CLASSIFICATION)
    assert report.is_valid  # Schema-valid...
    assert "broken_bio_sequence" in warning_codes(report)  # ...but inconsistent.


# --- rerank-pair (cross-encoder) -------------------------------------------


def test_rerank_pair_accepts_graded_labels() -> None:
    content = jsonl(
        [
            {"query": "vergi iadesi nasil alinir", "document": "Vergi iadesi rehberi", "label": 1},
            {"query": "vergi iadesi nasil alinir", "document": "Hava durumu", "label": 0},
            {"query": "vergi iadesi nasil alinir", "document": "Kismen ilgili", "label": 0.5},
        ]
    )
    report = validate_content(content, DatasetFormat.RERANK_PAIR)
    assert report.is_valid
    assert report.stats["unique_queries"] == 1
    assert report.stats["pairs_per_query"] == 3.0


def test_rerank_pair_rejects_out_of_range_labels() -> None:
    content = jsonl([{"query": "q", "document": "d", "label": 5}])
    report = validate_content(content, DatasetFormat.RERANK_PAIR)
    assert not report.is_valid
    assert report.errors[0].code == "label_out_of_range"


def test_rerank_pair_warns_when_every_pair_is_positive() -> None:
    """Without negatives ranking cannot be learned; the model says 1 to everything."""
    content = jsonl(
        [{"query": f"sorgu {i}", "document": f"belge {i}", "label": 1} for i in range(6)]
    )
    report = validate_content(content, DatasetFormat.RERANK_PAIR)
    assert "no_negatives" in warning_codes(report)
    assert "too_few_pairs_per_query" in warning_codes(report)


# --- image-classification --------------------------------------------------


def test_image_classification_accepts_relative_paths() -> None:
    content = jsonl(
        [
            {"image_path": "kedi/01.jpg", "label": "kedi", "width": 640, "height": 480},
            {"image_path": "kopek/01.jpg", "label": "kopek", "width": 640, "height": 480},
        ]
    )
    report = validate_content(content, DatasetFormat.IMAGE_CLASSIFICATION)
    assert report.is_valid
    assert report.stats["label_count"] == 2


def test_image_classification_refuses_path_traversal() -> None:
    """A dataset path cannot leave the root (Section 13.1)."""
    for path in ("/etc/passwd", "../../gizli.png", "a/../../b.png"):
        report = validate_content(
            jsonl([{"image_path": path, "label": "x"}]), DatasetFormat.IMAGE_CLASSIFICATION
        )
        assert not report.is_valid
        assert report.errors[0].code == "unsafe_image_path"


def test_image_classification_rejects_duplicates() -> None:
    content = jsonl(
        [{"image_path": "a/1.jpg", "label": "x"}, {"image_path": "a/1.jpg", "label": "y"}]
    )
    report = validate_content(content, DatasetFormat.IMAGE_CLASSIFICATION)
    assert report.errors[0].code == "duplicate_image_path"


# --- tabular ---------------------------------------------------------------


def test_tabular_infers_columns_from_rows() -> None:
    content = jsonl(
        [
            {"sure_ms": 120, "bayt": 4096, "protokol": "tcp", "label": "benign"},
            {"sure_ms": 5, "bayt": 40, "protokol": "udp", "label": "scan"},
        ]
    )
    report = validate_content(content, DatasetFormat.TABULAR)
    assert report.is_valid
    assert report.stats["feature_count"] == 3
    assert set(report.stats["numeric_features"]) == {"sure_ms", "bayt"}


def test_tabular_requires_a_label_column() -> None:
    content = jsonl([{"a": 1, "b": 2}])
    report = validate_content(content, DatasetFormat.TABULAR)
    assert not report.is_valid
    assert report.errors[0].code == "missing_label"


def test_tabular_warns_about_inconsistent_columns() -> None:
    content = jsonl(
        [
            {"a": 1, "b": 2, "label": "x"},
            {"a": 1, "c": 3, "label": "y"},
        ]
    )
    report = validate_content(content, DatasetFormat.TABULAR)
    assert "inconsistent_columns" in warning_codes(report)


def test_tabular_counts_missing_values() -> None:
    content = jsonl(
        [
            {"a": 1, "b": None, "label": "x"},
            {"a": 2, "b": None, "label": "y"},
            {"a": 3, "b": 9, "label": "x"},
        ]
    )
    report = validate_content(content, DatasetFormat.TABULAR)
    assert report.stats["missing_values"]["b"] == 2


# --- Media assets ------------------------------------------------------------


def test_asset_role_exists_and_is_distinct() -> None:
    """Image/audio datasets need a separate file role.

    Without this role the validation pipeline treats every PNG as JSONL,
    produces an `invalid_json` error per line and wrongly marks the dataset
    invalid. Exactly this happened on a real demo dataset.
    """
    from app.models.enums import DatasetFileRole

    assert DatasetFileRole.ASSET == "asset"
    assert DatasetFileRole.ASSET not in {
        DatasetFileRole.TRAIN,
        DatasetFileRole.VALIDATION,
        DatasetFileRole.TEST,
        DatasetFileRole.RAW,
        DatasetFileRole.MANIFEST,
    }


def test_binary_content_is_not_valid_jsonl() -> None:
    """PNG bytes produce errors if parsed as JSONL - so asset files must
    NEVER enter validation."""
    png_header = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    report = validate_content(png_header, DatasetFormat.IMAGE_CLASSIFICATION)
    assert not report.is_valid
    # PNG bytes are not even UTF-8: the encoding check catches them first.
    assert report.errors[0].code in {"invalid_json", "invalid_encoding"}


def test_pipeline_excludes_assets_from_parsing() -> None:
    """Pin the behaviour before reading the pipeline: asset files are separated."""
    import inspect

    from app.services import dataset_pipeline

    source = inspect.getsource(dataset_pipeline.process_version)
    assert "asset_files" in source
    assert "DatasetFileRole.ASSET" in source
    # Asset files are counted but their contents are not downloaded.
    assert "asset_count" in source


def test_runner_copies_assets_but_keeps_config_readable() -> None:
    """Thousands of images must not be written to the `config.json` file list."""
    import inspect

    from app.workers import runner

    source = inspect.getsource(runner._prepare_workspace)
    assert "DatasetFileRole.ASSET" in source
    assert "asset_count" in source


def test_image_classification_accepts_label_lists_as_multi_label() -> None:
    """`multi_label` could be selected in the template but list labels were rejected."""
    content = jsonl(
        [
            {"image_path": "1.png", "label": ["terminal", "koyu"]},
            {"image_path": "2.png", "label": ["tarayici", "acik", "acik"]},
            {"image_path": "3.png", "label": "terminal"},
        ]
    )
    report = validate_content(content, DatasetFormat.IMAGE_CLASSIFICATION)
    assert report.is_valid
    assert [row["label"] for row in report.rows] == [
        ["terminal", "koyu"],
        ["tarayici", "acik"],  # a repeated label is counted once
        "terminal",
    ]
    assert report.stats["multi_label"] is True
    assert report.stats["multi_label_rows"] == 2
    assert report.stats["label_distribution"] == {
        "terminal": 2,
        "koyu": 1,
        "tarayici": 1,
        "acik": 1,
    }
    assert "multi_label" in warning_codes(report)


def test_an_unusable_image_label_list_is_an_error() -> None:
    for label in ([], [""], [["ic", "ice"]], [True]):
        report = validate_content(
            jsonl([{"image_path": "1.png", "label": label}]), DatasetFormat.IMAGE_CLASSIFICATION
        )
        assert not report.is_valid
        assert report.errors[0].code == "invalid_label_list"


def test_single_label_images_are_not_reported_as_multi_label() -> None:
    content = jsonl([{"image_path": "1.png", "label": "a"}, {"image_path": "2.png", "label": "b"}])
    report = validate_content(content, DatasetFormat.IMAGE_CLASSIFICATION)
    assert "multi_label" not in report.stats
    assert "multi_label" not in warning_codes(report)


def test_text_classification_counts_its_multi_label_rows() -> None:
    content = jsonl(
        [
            {"text": "Hesabiniz askiya alindi, hemen giris yapin.", "label": ["phishing", "acil"]},
            {"text": "Toplanti notlari ekte, iyi calismalar.", "label": "normal"},
        ]
    )
    report = validate_content(content, DatasetFormat.TEXT_CLASSIFICATION)
    assert report.stats["multi_label_rows"] == 1
    assert report.stats["label_cardinality"] == 1.5


def test_multi_label_rows_are_summed_across_files() -> None:
    from app.services.dataset_pipeline import _merge_stats

    merged = _merge_stats(
        [
            {"stats": {"multi_label": True, "multi_label_rows": 3}},
            {"stats": {"label_count": 2}},
            {"stats": {"multi_label": True, "multi_label_rows": 2}},
        ]
    )
    assert merged["multi_label"] is True
    assert merged["multi_label_rows"] == 5


def test_the_multi_label_fact_is_read_from_the_aggregate() -> None:
    import types

    from app.services import dataset_facts

    def version(aggregate: dict) -> object:
        return types.SimpleNamespace(stats_json={"aggregate": aggregate})

    assert (
        dataset_facts.multi_label_rows(version({"multi_label": True, "multi_label_rows": 7})) == 7
    )
    # A version validated before the field was added: no count, data still multi-label.
    assert dataset_facts.multi_label_rows(version({"multi_label": True})) == 1
    assert dataset_facts.multi_label_rows(version({"label_count": 2})) == 0
    assert dataset_facts.multi_label_rows(None) == 0
