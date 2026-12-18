"""Import from remote sources (Hugging Face, Kaggle): live end-to-end tests.

On the Hugging Face side a small slice (`limit`) is pulled and the rows are
compared one to one with the source read DIRECTLY from datasets-server
(data accuracy). No Kaggle token is set: public datasets are tried
without a token.

These tests go to the internet (datasets-server.huggingface.co, kaggle.com).
Without a network the related tests are skipped.

Run:
    cd backend && .venv/bin/python -m pytest tests_live/test_live_remote_import.py -q
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
import zipfile
from collections import Counter
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from tests_live.conftest import Api
from tests_live.test_live_datasets import (
    audit_items,
    download,
    record_metric,
    short,
    wait_version,
)

HF_SERVER = "https://datasets-server.huggingface.co"
KAGGLE_API = "https://www.kaggle.com/api/v1"
HF_REF = "malhajar/alpaca-gpt4-tr"
HF_MAPPING = {
    "instruction": "instruction-turkish",
    "input": "input-turkish",
    "output": "output-turkish",
}
KAGGLE_SINGLE = "yasserh/titanic-dataset"
KAGGLE_MULTI = "uciml/iris"


def _online(url: str) -> bool:
    try:
        return httpx.get(url, timeout=10).status_code < 500
    except httpx.HTTPError:
        return False


needs_hf = pytest.mark.skipif(
    not _online(f"{HF_SERVER}/splits?dataset={HF_REF}"), reason="datasets-server unreachable"
)
needs_kaggle = pytest.mark.skipif(
    not _online("https://www.kaggle.com"), reason="kaggle.com unreachable"
)


# --- Helpers ------------------------------------------------------------------


def inspect(api: Api, **body: Any) -> httpx.Response:
    return api.post("/v1/datasets/import/inspect", json=body)


def start_import(api: Api, project_id: str, **body: Any) -> httpx.Response:
    payload = {"project_id": project_id, "name": f"qa-import-{short()}", **body}
    return api.post("/v1/datasets/import", json=payload)


def hf_source_rows(limit: int) -> list[dict[str, Any]]:
    """Reads the source INDEPENDENTLY of the platform (for comparison)."""
    rows: list[dict[str, Any]] = []
    while len(rows) < limit:
        length = min(100, limit - len(rows))
        params = {
            "dataset": HF_REF,
            "config": "default",
            "split": "train",
            "offset": len(rows),
            "length": length,
        }
        # Hugging Face's dataset server returns 502 now and then (live
        # 2026-10-14, Spark); the comparison source is requested again a few times.
        for attempt in range(4):
            response = httpx.get(f"{HF_SERVER}/rows", params=params, timeout=60)
            if response.status_code < 500:
                break
            time.sleep(5 * (attempt + 1))
        response.raise_for_status()
        page = [entry["row"] for entry in response.json()["rows"]]
        if not page:
            break
        rows.extend(page)
    return rows


def expected_mapping(
    rows: list[dict[str, Any]], mapping: dict[str, str], required: tuple[str, ...]
) -> tuple[list[dict[str, Any]], int]:
    """Documented mapping rule: rows with an empty required field are skipped; values -> text."""
    out: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        entry: dict[str, Any] = {}
        for field, column in mapping.items():
            value = row.get(column)
            if value is None:
                continue
            entry[field] = value if isinstance(value, list | dict) else str(value).strip()
        if any(not entry.get(field) for field in required):
            skipped += 1
            continue
        out.append(entry)
    return out, skipped


def kaggle_csv(ref: str, filename: str) -> list[dict[str, str]]:
    response = httpx.get(
        f"{KAGGLE_API}/datasets/download/{ref}", follow_redirects=True, timeout=120
    )
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive, archive.open(filename) as handle:
        text = handle.read().decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def imported_rows(api: Api, version: dict[str, Any]) -> list[dict[str, Any]]:
    raw = next(f for f in version["files"] if f["role"] == "raw")
    assert raw["filename"] == "imported.jsonl"
    content = download(api, version["id"], raw["id"]).decode("utf-8")
    return [json.loads(line) for line in content.split("\n") if line.strip()]


# --- Fixtures -----------------------------------------------------------------


@pytest.fixture(scope="module")
def project(qa_project: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    return qa_project("remote-import")


@pytest.fixture(scope="module")
def foreign_project(admin: Api) -> dict[str, Any]:
    return admin.ok(
        admin.post(
            "/v1/projects",
            json={
                "name": f"QA live import-foreign {short()}",
                "description": "Uyelik reddi (import).",
                "domain": "general",
            },
        ),
        201,
    )


@pytest.fixture(scope="module")
def hf_import(researcher: Api, project: dict[str, Any]) -> dict[str, Any]:
    """250 rows from HF, imported with the Turkish columns mapped."""
    started = time.perf_counter()
    dataset = researcher.ok(
        start_import(
            researcher,
            project["id"],
            source_type="huggingface",
            source_ref=HF_REF,
            dataset_format="instruction",
            task_type="llm-sft",
            split="train",
            config="default",
            mapping=HF_MAPPING,
            limit=250,
            license="CC-BY-NC-4.0",
        ),
        201,
    )
    version = wait_version(researcher, dataset["latest_version"]["id"], timeout=600)
    record_metric("hf_import_250_rows_seconds", round(time.perf_counter() - started, 2))
    return {**dataset, "version": version}


# --- Hugging Face -------------------------------------------------------------


@needs_hf
def test_hf_inspect_suggests_mapping(researcher: Api) -> None:
    body = researcher.ok(
        inspect(
            researcher, source_type="huggingface", source_ref=HF_REF, dataset_format="instruction"
        )
    )
    assert body["ref"] == HF_REF
    assert body["config"] == "default" and body["split"] == "train"
    assert {"config": "default", "split": "train"} in body["available"]
    assert {"instruction-turkish", "output-turkish", "input-turkish"} <= set(body["columns"])
    assert 1 <= len(body["rows"]) <= 20
    assert body["required_fields"] == ["instruction", "output"]
    assert body["optional_fields"] == ["input", "system"]
    # An exact name match is tried first.
    assert body["suggested_mapping"] == {
        "instruction": "instruction",
        "output": "output",
        "input": "input",
    }


@needs_hf
def test_hf_import_matches_source_exactly(
    researcher: Api, admin: Api, hf_import: dict[str, Any]
) -> None:
    """The imported rows are EXACTLY the same as the rows read independently from the source."""
    version = hf_import["version"]
    assert version["status"] == "ready", version["validation_errors_json"]
    source = hf_source_rows(250)
    assert len(source) == 250
    expected, skipped = expected_mapping(source, HF_MAPPING, ("instruction", "output"))
    assert version["row_count"] == len(expected) == 250 - skipped

    got = imported_rows(researcher, version)
    assert got == expected, "the content differs from the source"
    # Line breaks and Turkish characters are kept.
    assert any("\n" in row["output"] for row in got)
    assert any(ch in json.dumps(got, ensure_ascii=False) for ch in "şğıöçü")

    assert hf_import["source_type"] == "huggingface"
    assert hf_import["source_ref"] == HF_REF
    assert hf_import["license"] == "CC-BY-NC-4.0"
    plan = version["lineage_json"]["import"]
    assert plan["mapping"] == HF_MAPPING and plan["limit"] == 250 and plan["split"] == "train"

    preview = researcher.ok(researcher.get(f"/v1/dataset-versions/{version['id']}/preview?limit=3"))
    assert preview["total"] == len(expected)
    assert preview["rows"][0]["data"]["instruction"] == expected[0]["instruction"]

    logged = audit_items(admin, action="dataset.import", object_id=hf_import["id"])
    assert logged and logged[0]["detail"]["source_ref"] == HF_REF
    assert logged[0]["detail"]["limit"] == 250


@needs_hf
def test_hf_import_card_records_provenance(researcher: Api, hf_import: dict[str, Any]) -> None:
    card = researcher.ok(researcher.get(f"/v1/datasets/{hf_import['id']}/card"))
    assert HF_REF in card["generated_markdown"]


@needs_hf
def test_hf_import_reports_skipped_rows(researcher: Api, hf_import: dict[str, Any]) -> None:
    detail = researcher.ok(researcher.get(f"/v1/datasets/{hf_import['id']}"))
    version = researcher.ok(researcher.get(f"/v1/dataset-versions/{hf_import['version']['id']}"))
    blob = json.dumps(detail) + json.dumps(version)
    assert "skipped_rows" in blob or "imported_rows" in blob


@needs_hf
def test_hf_negative_refs(researcher: Api, project: dict[str, Any]) -> None:
    bad = inspect(
        researcher,
        source_type="huggingface",
        source_ref="imdb",
        dataset_format="text-classification",
    )
    assert bad.status_code == 422 and bad.json()["code"] == "invalid_source_ref"
    spaced = inspect(
        researcher, source_type="huggingface", source_ref="a b/c", dataset_format="raw-text"
    )
    assert spaced.status_code == 422

    missing = inspect(
        researcher,
        source_type="huggingface",
        source_ref="qa-nonexistent-org-xyz/nothing-here-123",
        dataset_format="instruction",
    )
    # For a repo that does not exist on Hugging Face some installs get 404, others (no token
    # or a narrow-scope token: Mac) 401; on 401 both possibilities are stated together.
    assert missing.status_code in (404, 409), missing.text[:200]
    if missing.status_code == 409:
        assert missing.json()["code"] == "hf_not_found_or_gated", missing.text[:200]
    assert "not found" in missing.json()["message"]

    # Gated repo: if the token has no access, either "gated" or a clear refusal.
    gated = inspect(
        researcher,
        source_type="huggingface",
        source_ref="bigcode/the-stack",
        dataset_format="raw-text",
    )
    assert gated.status_code in (404, 409), gated.text[:200]
    record_metric(
        "hf_gated_inspect_response", {"status": gated.status_code, "code": gated.json()["code"]}
    )

    # The import endpoint applies the same identity rule; it leaves no empty dataset.
    name = f"qa-bad-ref-{short()}"
    response = researcher.post(
        "/v1/datasets/import",
        json={
            "project_id": project["id"],
            "name": name,
            "source_type": "huggingface",
            "source_ref": "imdb",
            "dataset_format": "instruction",
            "task_type": "llm-sft",
            "mapping": {"instruction": "a", "output": "b"},
        },
    )
    assert response.status_code == 422
    leftovers = researcher.ok(
        researcher.get("/v1/datasets", params={"project_id": project["id"], "search": name})
    )
    assert leftovers["total"] == 0, "an empty dataset was created with invalid credentials"


@needs_hf
def test_hf_mapping_validation(researcher: Api, project: dict[str, Any]) -> None:
    name = f"qa-eksik-esleme-{short()}"
    incomplete = start_import(
        researcher,
        project["id"],
        name=name,
        source_type="huggingface",
        source_ref=HF_REF,
        dataset_format="instruction",
        task_type="llm-sft",
        mapping={"instruction": "instruction-turkish"},
    )
    assert incomplete.status_code == 422
    assert incomplete.json()["code"] == "mapping_incomplete"
    assert "output" in incomplete.json()["message"]

    not_importable = start_import(
        researcher,
        project["id"],
        name=name,
        source_type="huggingface",
        source_ref=HF_REF,
        dataset_format="messages",
        task_type="llm-sft",
        mapping={},
    )
    assert not_importable.status_code == 422
    assert not_importable.json()["code"] == "format_not_importable"
    leftovers = researcher.ok(
        researcher.get("/v1/datasets", params={"project_id": project["id"], "search": name})
    )
    assert leftovers["total"] == 0

    too_many = start_import(
        researcher,
        project["id"],
        source_type="huggingface",
        source_ref=HF_REF,
        dataset_format="instruction",
        task_type="llm-sft",
        mapping=HF_MAPPING,
        limit=500_000,
    )
    assert too_many.status_code == 422


@needs_hf
def test_hf_mapping_to_missing_column_fails_clearly(
    researcher: Api, project: dict[str, Any]
) -> None:
    """Mapping to a missing column: the import is accepted, the job fails with 'no rows left'."""
    dataset = researcher.ok(
        start_import(
            researcher,
            project["id"],
            source_type="huggingface",
            source_ref=HF_REF,
            dataset_format="instruction",
            task_type="llm-sft",
            split="train",
            mapping={"instruction": "yok_kolon", "output": "output-turkish"},
            limit=20,
        ),
        201,
    )
    version = wait_version(researcher, dataset["latest_version"]["id"], timeout=300)
    assert version["status"] == "invalid"
    error = version["validation_errors_json"][0]
    assert error["code"] == "import_failed"
    assert "mapping" in error["message"].lower()


@needs_hf
def test_failed_import_keeps_reason_after_revalidate(
    researcher: Api, project: dict[str, Any]
) -> None:
    dataset = researcher.ok(
        start_import(
            researcher,
            project["id"],
            source_type="huggingface",
            source_ref=HF_REF,
            dataset_format="instruction",
            task_type="llm-sft",
            split="validation",  # not in this dataset
            mapping=HF_MAPPING,
            limit=10,
        ),
        201,
    )
    version_id = dataset["latest_version"]["id"]
    version = wait_version(researcher, version_id, timeout=300)
    assert version["status"] == "invalid"
    assert version["validation_errors_json"][0]["code"] == "import_failed"
    # The UI shows a 'Yeniden dogrula' (revalidate) button on an 'invalid' version.
    researcher.ok(researcher.post(f"/v1/dataset-versions/{version_id}/revalidate"))
    again = wait_version(researcher, version_id, timeout=300)
    assert again["validation_errors_json"], "the user can no longer see why it is invalid"


@needs_hf
def test_hf_inspect_unknown_split_is_rejected(researcher: Api) -> None:
    response = inspect(
        researcher,
        source_type="huggingface",
        source_ref=HF_REF,
        dataset_format="instruction",
        split="validation",
    )
    assert response.status_code in (404, 422), response.json().get("split")


@needs_hf
def test_remote_import_roles_and_membership(
    researcher: Api,
    viewer: Api,
    project: dict[str, Any],
    foreign_project: dict[str, Any],
    hf_import: dict[str, Any],
) -> None:
    body = {"source_type": "huggingface", "source_ref": HF_REF, "dataset_format": "instruction"}
    assert viewer.post("/v1/datasets/import/inspect", json=body).status_code == 403
    denied = viewer.post(
        "/v1/datasets/import",
        json={
            **body,
            "project_id": project["id"],
            "name": f"viewer-{short()}",
            "task_type": "llm-sft",
            "mapping": HF_MAPPING,
        },
    )
    assert denied.status_code == 403
    foreign = start_import(
        researcher, foreign_project["id"], **body, task_type="llm-sft", mapping=HF_MAPPING, limit=5
    )
    assert foreign.status_code == 403
    duplicate = start_import(
        researcher,
        project["id"],
        name=hf_import["name"],
        **body,
        task_type="llm-sft",
        mapping=HF_MAPPING,
        limit=5,
    )
    assert duplicate.status_code == 409


# --- Kaggle (NO token) --------------------------------------------------------


@pytest.fixture(scope="module")
def titanic_import(researcher: Api, project: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    dataset = researcher.ok(
        start_import(
            researcher,
            project["id"],
            source_type="kaggle",
            source_ref=KAGGLE_SINGLE,
            file="Titanic-Dataset.csv",
            dataset_format="tabular",
            modality="tabular",
            task_type="tabular-classification",
            mapping={"label": "Survived"},
            limit=5000,
        ),
        201,
    )
    version = wait_version(researcher, dataset["latest_version"]["id"], timeout=600)
    record_metric("kaggle_titanic_import_seconds", round(time.perf_counter() - started, 2))
    return {**dataset, "version": version}


@needs_kaggle
def _csv_column_kind(values: list[str]) -> str:
    present = [v.strip() for v in values if v.strip()]
    if not present:
        return "text"
    if all(re.fullmatch(r"[+-]?(0|[1-9][0-9]*)", v) for v in present):
        return "int"
    if all(
        re.fullmatch(r"[+-]?((0|[1-9][0-9]*)(\.[0-9]+)?|\.[0-9]+)([eE][+-]?[0-9]+)?", v)
        for v in present
    ):
        return "float"
    return "text"


def _csv_typed(value: str, kind: str) -> Any:
    if not value.strip():
        return None
    if kind == "int":
        return int(value.strip())
    if kind == "float":
        return float(value.strip())
    return value


def test_kaggle_public_csv_without_token(researcher: Api, titanic_import: dict[str, Any]) -> None:
    """Guide: a public dataset downloads without a token. The rows match the source."""
    inspected = researcher.ok(
        inspect(
            researcher, source_type="kaggle", source_ref=KAGGLE_SINGLE, dataset_format="tabular"
        )
    )
    assert inspected["file"] == "Titanic-Dataset.csv"
    assert inspected["available_files"] == ["Titanic-Dataset.csv"]
    assert inspected["suggested_mapping"] == {}  # 'Survived' is not in the hint list
    assert "Survived" in inspected["columns"]

    version = titanic_import["version"]
    assert version["status"] == "ready", version["validation_errors_json"][:3]
    source = kaggle_csv(KAGGLE_SINGLE, "Titanic-Dataset.csv")
    assert version["row_count"] == len(source) == 891

    got = imported_rows(researcher, version)
    # Numeric columns arrive as numbers, empty cells as None (BUG-import-6);
    # the expected value is built INDEPENDENTLY with the same rule.
    kinds = {column: _csv_column_kind([row[column] for row in source]) for column in source[0]}
    expected = []
    for row in source:
        entry = {k: _csv_typed(v, kinds[k]) for k, v in row.items() if k != "Survived"}
        entry["label"] = row["Survived"].strip()
        expected.append(entry)
    assert got == expected
    aggregate = version["stats_json"]["aggregate"]
    assert aggregate["label_distribution"] == dict(
        Counter(r["Survived"] for r in source).most_common()
    )
    assert aggregate["feature_count"] == 11


@needs_kaggle
def test_kaggle_csv_numeric_columns_stay_numeric(titanic_import: dict[str, Any]) -> None:
    aggregate = titanic_import["version"]["stats_json"]["aggregate"]
    assert {"Age", "Fare", "Pclass"} <= set(aggregate["numeric_features"]), aggregate[
        "numeric_features"
    ]
    # An empty cell must count as a missing value (not '').
    assert aggregate["missing_values"].get("Age", 0) > 0


@needs_kaggle
def test_kaggle_multi_file_archive(researcher: Api, project: dict[str, Any]) -> None:
    body = researcher.ok(
        inspect(researcher, source_type="kaggle", source_ref=KAGGLE_MULTI, dataset_format="tabular")
    )
    assert sorted(body["available_files"]) == ["Iris.csv", "database.sqlite"]
    assert body["file"] == "Iris.csv"
    not_csv = inspect(
        researcher,
        source_type="kaggle",
        source_ref=KAGGLE_MULTI,
        dataset_format="tabular",
        file="database.sqlite",
    )
    assert not_csv.status_code == 404
    record_metric("kaggle_non_csv_message", not_csv.json()["message"])

    dataset = researcher.ok(
        start_import(
            researcher,
            project["id"],
            source_type="kaggle",
            source_ref=KAGGLE_MULTI,
            file="Iris.csv",
            dataset_format="text-classification",
            task_type="text-classification",
            mapping={"text": "Id", "label": "Species"},
            limit=1000,
        ),
        201,
    )
    version = wait_version(researcher, dataset["latest_version"]["id"], timeout=600)
    # 'Id' (1..150) is too short as text: rows shorter than 3 characters are invalid.
    assert version["status"] == "invalid"
    assert {e["code"] for e in version["validation_errors_json"]} == {"text_too_short"}

    tabular = researcher.ok(
        start_import(
            researcher,
            project["id"],
            source_type="kaggle",
            source_ref=KAGGLE_MULTI,
            file="Iris.csv",
            dataset_format="tabular",
            modality="tabular",
            task_type="tabular-classification",
            mapping={"label": "Species"},
        ),
        201,
    )
    version = wait_version(researcher, tabular["latest_version"]["id"], timeout=600)
    assert version["status"] == "ready"
    assert version["row_count"] == 150
    assert version["stats_json"]["aggregate"]["label_distribution"] == {
        "Iris-setosa": 50,
        "Iris-versicolor": 50,
        "Iris-virginica": 50,
    }


@needs_kaggle
def test_kaggle_import_without_file_uses_first_csv(
    researcher: Api, project: dict[str, Any]
) -> None:
    dataset = researcher.ok(
        start_import(
            researcher,
            project["id"],
            source_type="kaggle",
            source_ref=KAGGLE_SINGLE,
            dataset_format="tabular",
            modality="tabular",
            task_type="tabular-classification",
            mapping={"label": "Survived"},
            limit=50,
        ),
        201,
    )
    version = wait_version(researcher, dataset["latest_version"]["id"], timeout=600)
    assert version["status"] == "ready", version["validation_errors_json"]


@needs_kaggle
def test_kaggle_private_or_competition_message(researcher: Api) -> None:
    """Private/missing/competition source without a token: a clear refusal message must come."""
    for ref in ("qa-nonexistent-user-xyz/nothing-here-123", "c/titanic"):
        response = inspect(
            researcher, source_type="kaggle", source_ref=ref, dataset_format="tabular"
        )
        assert response.status_code in (404, 409), response.text[:200]
        message = response.json()["message"]
        assert "token" in message.lower()
        record_metric(
            f"kaggle_message_{ref.split('/')[0]}",
            {"status": response.status_code, "message": message},
        )


def test_tsv_is_parsed_with_tab_delimiter() -> None:
    """A .tsv can be picked in a Kaggle archive; the delimiter must be a tab (local service call).

    No small, public, single-TSV Kaggle dataset could be found, so the service
    function is called directly.
    """
    from app.services import dataset_import

    columns, rows = dataset_import._read_csv(b"text\tlabel\nmerhaba dunya\tpozitif\n", None)
    assert columns == ["text", "label"]
    assert rows == [{"text": "merhaba dunya", "label": "pozitif"}]
