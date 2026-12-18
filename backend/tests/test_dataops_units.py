"""Unit tests for the data pipeline fixes (no database needed).

Each test maps to a live QA finding (BUG-datasets-N, BUG-import-N,
BUG-evalexp-N); the finding code is in the comment next to the test name.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.models.enums import DatasetFormat
from app.services.dataset_leakage import row_text, scan_internal_duplicates, scan_leakage
from app.services.dataset_split import SplitConfig, assign_splits
from app.services.dataset_validation import parse_rows, validate_content

TRAINING_ROOT = Path(__file__).resolve().parents[2] / "training"


def _jsonl(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode()


# --- BUG-datasets-1: meaningful row text in every format ----------------------

FORMAT_ROWS: dict[str, Any] = {
    "preference": lambda i: {
        "prompt": f"soru {i} hakkinda",
        "chosen": f"iyi cevap {i}",
        "rejected": f"kotu cevap {i}",
    },
    "rerank-pair": lambda i: {"query": f"sorgu {i}", "document": f"belge {i} metni", "label": 1.0},
    "token-classification": lambda i: {
        "tokens": [f"k{i}", "ve", "digeri"],
        "tags": ["B-X", "O", "O"],
    },
    "tabular": lambda i: {"f_num": i * 1.5, "f_cat": "x", "label": "a"},
    "image-classification": lambda i: {"image_path": f"img_{i}.png", "label": "a"},
}


@pytest.mark.parametrize("fmt", sorted(FORMAT_ROWS))
def test_row_text_is_never_empty_for_any_format(fmt: str) -> None:
    row = FORMAT_ROWS[fmt](1)
    assert row_text(row, fmt).strip()
    # Even without a format it does not fall back to empty text.
    assert row_text(row).strip()


@pytest.mark.parametrize("fmt", sorted(FORMAT_ROWS))
def test_leakage_and_duplicates_work_in_every_format(fmt: str) -> None:
    make = FORMAT_ROWS[fmt]
    train = [make(i) for i in range(30)]
    test = [dict(r) for r in train[:5]] + [make(100 + i) for i in range(5)]
    rows = train + test
    assignments = ["train"] * 30 + ["test"] * 10
    leakage = scan_leakage(rows, assignments, threshold=0.8, dataset_format=fmt)
    assert leakage["leaked_eval_count"] >= 5, leakage
    duplicates = scan_internal_duplicates(rows, dataset_format=fmt)
    # 40 rows contain 5 deliberate duplicates; previously 39 were counted as "duplicates".
    assert duplicates["exact_duplicate_count"] == 5, duplicates


# --- BUG-datasets-2: encoding ------------------------------------------------


def test_cp1254_file_is_rejected_with_line_and_hint() -> None:
    # s-cedilla, dotless i, g-breve: single-byte Turkish letters in cp1254.
    turkish = "".join(chr(code) for code in (0x15F, 0x131, 0x11F))
    rows = [{"text": f"Supheli giris denemesi {turkish}", "label": f"sald{turkish}"}]
    content = _jsonl(rows).decode().encode("cp1254")
    report = validate_content(content, DatasetFormat.TEXT_CLASSIFICATION)
    assert not report.is_valid
    error = report.errors[0]
    assert error.code == "invalid_encoding"
    assert error.line == 1
    assert "Windows-1254" in error.message


def test_utf8_bom_is_accepted() -> None:
    content = b"\xef\xbb\xbf" + _jsonl([{"text": "bom ile baslar", "label": "a"}] * 2)
    report = validate_content(content, DatasetFormat.TEXT_CLASSIFICATION)
    assert report.is_valid, [e.to_dict() for e in report.errors]
    assert report.had_bom is True


# --- BUG-datasets-7: .json array ----------------------------------------------


def test_json_array_is_parsed_with_element_numbers() -> None:
    payload = json.dumps(
        [{"text": "birinci satir", "label": "a"}, {"text": "ikinci", "label": "b"}]
    )
    parsed = parse_rows(payload.encode())
    assert parsed.layout == "json-array"
    assert [r["__line__"] for r in parsed.rows] == [1, 2]


def test_jsonl_with_a_leading_array_line_is_not_mistaken_for_json_array() -> None:
    content = b'[1,2,3]\n{"text": "gecerli satir", "label": "a"}\n'
    parsed = parse_rows(content)
    assert parsed.layout == "jsonl"
    assert parsed.errors[0].code == "not_an_object" and parsed.errors[0].line == 1


# --- BUG-datasets-4: deeply nested JSON ---------------------------------------


def test_deeply_nested_json_is_a_row_error_not_a_crash() -> None:
    depth = 100_000
    content = (
        _jsonl([{"text": "normal satir bir", "label": "a"}])
        + ('{"text": "ic ice", "label": "b", "meta": ' + "[" * depth + "]" * depth + "}\n").encode()
    )
    report = validate_content(content, DatasetFormat.TEXT_CLASSIFICATION)
    codes = {e.code for e in report.errors}
    assert "too_deeply_nested" in codes
    assert report.valid_row_count == 1


# --- BUG-datasets-3: empty file ------------------------------------------------


@pytest.mark.parametrize("content", [b"", b"\n\n  \n"])
def test_empty_file_has_an_explicit_error(content: bytes) -> None:
    report = validate_content(content, DatasetFormat.TEXT_CLASSIFICATION)
    assert [e.code for e in report.errors] == ["empty_file"]


# --- BUG-datasets-16: group_by extra field -------------------------------------


@pytest.mark.parametrize(
    ("fmt", "make"),
    [
        ("text-classification", lambda i: {"text": f"metin numarasi {i}", "label": "a"}),
        ("instruction", lambda i: {"instruction": f"soru {i}", "output": f"cevap {i}"}),
        (
            "messages",
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"merhaba {i}"},
                    {"role": "assistant", "content": f"selam {i}"},
                ]
            },
        ),
    ],
)
def test_group_by_sees_metadata_fields(fmt: str, make: Any) -> None:
    rows = [{**make(i), "kaynak_belge": f"doc{i % 6}"} for i in range(30)]
    report = validate_content(_jsonl(rows), DatasetFormat(fmt))
    assert report.is_valid
    assignments, _ = assign_splits(
        report.rows,
        SplitConfig(group_by="kaynak_belge", train_ratio=0.6, validation_ratio=0.2, test_ratio=0.2),
    )
    by_group: dict[str, set[str]] = {}
    for row, split in zip(rows, assignments, strict=True):
        by_group.setdefault(row["kaynak_belge"], set()).add(split)
    assert all(len(splits) == 1 for splits in by_group.values())


def test_metadata_does_not_change_the_content_hash() -> None:
    from app.services.dataset_split import compute_content_hash

    plain = validate_content(
        _jsonl([{"text": "ayni metin", "label": "a"}]), DatasetFormat.TEXT_CLASSIFICATION
    )
    extra = validate_content(
        _jsonl([{"text": "ayni metin", "label": "a", "kaynak": "x"}]),
        DatasetFormat.TEXT_CLASSIFICATION,
    )
    assert compute_content_hash(plain.rows) == compute_content_hash(extra.rows)


# --- BUG-labeling-1: multi-label ------------------------------------------------


def test_multi_label_rows_are_valid_text_classification() -> None:
    rows = [{"text": f"olay kaydi {i}", "label": ["normal", "belirsiz_olay"]} for i in range(3)]
    report = validate_content(_jsonl(rows), DatasetFormat.TEXT_CLASSIFICATION)
    assert report.is_valid, [e.to_dict() for e in report.errors]
    assert report.stats["multi_label"] is True
    assert report.stats["label_distribution"] == {"normal": 3, "belirsiz_olay": 3}
    assert any(w["code"] == "multi_label" for w in report.warnings)


def test_empty_label_list_is_rejected() -> None:
    report = validate_content(
        _jsonl([{"text": "olay kaydi", "label": []}]), DatasetFormat.TEXT_CLASSIFICATION
    )
    assert report.errors[0].code == "invalid_label_list"


# --- Remote import: BUG-import-3/5/6/7 and Kaggle messages ----------------------


def test_tsv_uses_tab_delimiter() -> None:
    from app.services import dataset_import

    columns, rows = dataset_import._read_csv(b"text\tlabel\nmerhaba dunya\tpozitif\n", None)
    assert columns == ["text", "label"]
    assert rows == [{"text": "merhaba dunya", "label": "pozitif"}]


def test_csv_numeric_columns_are_typed_and_blanks_are_missing() -> None:
    from app.services import dataset_import

    data = b"Age,Fare,Pclass,Zip,Name\n22,7.25,3,01234,Ali\n,71.28,1,02000,Ayse\n"
    _, rows = dataset_import._read_csv(data, None)
    assert rows[0]["Age"] == 22 and rows[0]["Fare"] == 7.25 and rows[0]["Pclass"] == 3
    assert rows[1]["Age"] is None  # an empty cell is a missing value, not ""
    assert rows[0]["Zip"] == "01234"  # the leading zero is kept
    assert rows[0]["Name"] == "Ali"


def test_hf_unknown_split_or_config_is_rejected() -> None:
    from app.services.dataset_import import choose_hf_split

    splits = [{"config": "default", "split": "train"}, {"config": "default", "split": "test"}]
    assert choose_hf_split(splits, config=None, split=None) == {
        "config": "default",
        "split": "train",
    }
    with pytest.raises(ValidationError) as missing_split:
        choose_hf_split(splits, config=None, split="validation")
    assert missing_split.value.code == "split_not_found"
    with pytest.raises(ValidationError) as missing_config:
        choose_hf_split(splits, config="yok", split=None)
    assert missing_config.value.code == "config_not_found"


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


async def test_kaggle_import_without_file_uses_the_first_csv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import dataset_import

    archive = _zip({"notes.txt": b"x", "data.csv": b"a,label\n1,x\n2,y\n", "b.csv": b"z\n1\n"})

    async def fake_download(ref: str, token: str | None) -> bytes:
        return archive

    monkeypatch.setattr(dataset_import, "_kaggle_download", fake_download)
    rows, chosen = await dataset_import.fetch_kaggle_rows(
        "o/d", filename=None, limit=10, token=None
    )
    inspected = await dataset_import.inspect_kaggle("o/d", filename=None, token=None)
    assert chosen == inspected["file"] == "data.csv"
    assert rows == [{"a": 1, "label": "x"}, {"a": 2, "label": "y"}]


def test_kaggle_non_csv_file_message_is_accurate() -> None:
    from app.services.dataset_import import _pick_csv

    archive = io.BytesIO(_zip({"Iris.csv": b"a\n1\n", "database.sqlite": b"x"}))
    with zipfile.ZipFile(archive) as z, pytest.raises(NotFoundError) as info:
        _pick_csv(z, "database.sqlite")
    assert info.value.code == "file_not_csv"
    assert "is not CSV/TSV" in info.value.message


async def test_kaggle_competitions_get_an_explicit_message() -> None:
    from app.services.dataset_import import _kaggle_download

    with pytest.raises(ConflictError) as info:
        await _kaggle_download("c/titanic", None)
    assert info.value.code == "kaggle_competition_unsupported"
    assert "token" in info.value.message.lower()


@pytest.mark.parametrize(
    ("outcome", "code", "detail"),
    [
        ("connect_error", "kaggle_unreachable", {"error": "ConnectError"}),
        (503, "kaggle_unavailable", {"status": 503}),
        (429, "kaggle_unavailable", {"status": 429}),
    ],
)
async def test_kaggle_network_failures_are_explained_not_500(
    monkeypatch: pytest.MonkeyPatch, outcome: Any, code: str, detail: dict[str, Any]
) -> None:
    """Live (Arch, 2026-12-15): Kaggle import returned 500 when there was no network."""
    import httpx
    from app.services.dataset_import import _kaggle_download

    def handler(request: httpx.Request) -> httpx.Response:
        if outcome == "connect_error":
            raise httpx.ConnectError("Temporary failure in name resolution", request=request)
        return httpx.Response(outcome)

    real_client = httpx.AsyncClient

    def client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    with pytest.raises(ConflictError) as info:
        await _kaggle_download("owner/dataset", None)
    assert info.value.code == code
    assert info.value.detail == detail


# --- Export: BUG-evalexp-12/13/19 and error text ---------------------------------


def test_hub_publication_artifact_gets_a_non_null_record() -> None:
    """BUG-evalexp-19: `s3_key: None` was written to a NOT NULL column and raised IntegrityError."""
    from app.workers.export_runner import external_record, is_external

    artifact = {
        "name": "huggingface-hub",
        "type": "hub-publication",
        "s3_key": None,
        "bucket": None,
        "size_bytes": 1234,
        "file_count": 2,
        "repo_id": "kurum/model",
        "repo_url": "https://huggingface.co/kurum/model",
        "commit_url": "https://huggingface.co/kurum/model/commit/abc",
        "files": [{"name": "README.md"}, {"name": "adapter_model.safetensors"}],
        "private": True,
        "source": "adapter",
    }
    assert is_external(artifact)
    record = external_record(artifact, {"source_run_id": "r1"})
    assert record["s3_key"] == artifact["commit_url"]
    assert record["bucket"] == "external"
    assert record["size_bytes"] == 1234
    assert record["artifact_type"] == "hub-publication"
    assert record["metadata"]["repo_id"] == "kurum/model"
    assert record["metadata"]["files"] == ["README.md", "adapter_model.safetensors"]


def test_export_failures_speak_about_exports_not_training() -> None:
    from app.compute.base import EXIT_CODE_TO_ERROR, EXIT_GENERIC_ERROR, RunOutcome
    from app.workers.export_runner import export_failure_message

    code, message = EXIT_CODE_TO_ERROR[EXIT_GENERIC_ERROR]
    text = export_failure_message(RunOutcome(exit_code=1, error_code=code, error_message=message))
    assert text.startswith("Export")
    assert "Training" not in text


def test_vllm_is_refused_before_queueing_on_host(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import settings
    from app.models.enums import ExportTarget
    from app.services import exports

    monkeypatch.setattr(settings, "compute_provider", "local-process")
    with pytest.raises(ValidationError) as info:
        exports.assert_target_runs_here(ExportTarget.VLLM_READY)
    assert info.value.code == "target_not_supported_on_host"
    exports.assert_target_runs_here(ExportTarget.ADAPTER_ONLY)  # runs on the host
    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    exports.assert_target_runs_here(ExportTarget.VLLM_READY)  # allowed on the container path


def test_full_model_versions_do_not_offer_the_adapter_source() -> None:
    from app.services.hub_publish import evaluate_readiness

    base = {
        "is_mock": False,
        "status": "validated",
        "base_license": "apache-2.0",
        "has_checkpoint": True,
        "token_configured": True,
        "completed_export_targets": set(),
        "dossier_gaps": [],
    }
    full = evaluate_readiness(**base, produces_adapter=False)
    assert "adapter" not in full.available_sources
    assert full.can_publish is False
    assert any(b.code == "no_publishable_source" for b in full.blockers)
    lora = evaluate_readiness(**base, produces_adapter=True)
    assert lora.available_sources == ["adapter"] and lora.can_publish is True
    merged = evaluate_readiness(
        **{**base, "completed_export_targets": {"merged-safetensors"}}, produces_adapter=False
    )
    assert merged.available_sources == ["merged"]


# --- Training reader: reads what validation accepts -------------------------------


@pytest.fixture
def training_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """`training/common/data.py` is loaded in isolation (see test_export_artifacts)."""
    monkeypatch.setenv("WORKSPACE", str(tmp_path))
    monkeypatch.syspath_prepend(str(TRAINING_ROOT))
    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]
    import common.data as data

    yield data

    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]


def test_media_paths_resolve_like_the_validator(training_data: Any) -> None:
    """Validation matches on the last part of the path; training must find it the same way.

    Live (2026-10-09): `media/beans_train_00784.jpg` passed validation, and image
    training looked for `/workspace/data/media/...` and failed with FileNotFoundError.
    """
    data_dir = training_data.DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "0001.png").write_bytes(b"x")
    nested = data_dir / "gorseller"
    nested.mkdir()
    (nested / "0002.png").write_bytes(b"y")
    assert training_data.media_path("gorseller/0001.png") == data_dir / "0001.png"
    assert training_data.media_path("gorseller/0002.png") == nested / "0002.png", (
        "the path if it exists"
    )
    assert training_data.media_path("0001.png", data_dir) == data_dir / "0001.png"


def test_training_reads_json_array_bom_and_non_jsonl_names(training_data: Any) -> None:
    data_dir = training_data.DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "dizi.json").write_text(
        json.dumps([{"text": "bir", "label": "a"}, {"text": "iki", "label": "b"}]), encoding="utf-8"
    )
    (data_dir / "bom.jsonl").write_bytes(b"\xef\xbb\xbf" + _jsonl([{"text": "uc", "label": "a"}]))
    (data_dir / "_splits.jsonl").write_text(
        "\n".join(
            json.dumps({"index": i, "split": s}) for i, s in enumerate(["train", "test", "train"])
        ),
        encoding="utf-8",
    )
    splits = training_data.load_dataset_rows(
        {
            "dataset": {
                "files": [
                    {"filename": "dizi.json", "role": "raw"},
                    {"filename": "bom.jsonl", "role": "raw"},
                    {"filename": "_splits.jsonl", "role": "manifest"},
                ]
            }
        }
    )
    assert [r["text"] for r in splits["train"]] == ["bir", "uc"]
    assert [r["text"] for r in splits["test"]] == ["iki"]
