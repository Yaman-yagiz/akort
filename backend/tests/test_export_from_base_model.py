"""GGUF export from a base model (no training): source, imatrix and evaluation text.

Every export used to be tied to a trained model version; to quantize an open
model as is (like BILGE 9B) the base model becomes the source (0041). The
imatrix and evaluation text are read from a ready dataset version of the same
project and written to the workspace before the container starts.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = requires_docker

ROWS = [
    {"text": f"Paragraf {i}: Ankara Türkiye'nin başkentidir ve İç Anadolu'dadır."}
    for i in range(30)
]


async def _text_version(client: Any, headers: dict[str, str], project_id: str) -> str:
    from app.services.dataset_pipeline import process_version

    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"calib-{uuid.uuid4().hex[:6]}",
            "modality": "text",
            "task_type": "llm-pretrain",
            "dataset_format": "raw-text",
            "classification": "public",
        },
        headers=headers,
    )
    assert created.status_code == 201, created.text
    version_id = created.json()["latest_version"]["id"]
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in ROWS) + "\n"
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("t.jsonl", content.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=headers,
    )
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={"leakage_threshold": 0.8},
        headers=headers,
    )
    result = await process_version(uuid.UUID(version_id))
    assert result["status"] == "ready", result
    return str(version_id)


async def _project(client: Any, headers: dict[str, str]) -> str:
    """Each test gets its own project: queued jobs stay around between tests."""
    created = await client.post(
        "/api/v1/projects",
        json={"name": f"gguf-{uuid.uuid4().hex[:8]}", "description": "GGUF export test"},
        headers=headers,
    )
    assert created.status_code == 201, created.text
    return str(created.json()["id"])


async def _catalog_id(hf_id: str) -> str:
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as session:
        row = (
            await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.hf_id == hf_id))
        ).scalar_one()
        return str(row.id)


def _body(base_model_id: str, project_id: Any, **config: Any) -> dict[str, Any]:
    return {
        "base_model_id": base_model_id,
        "project_id": str(project_id),
        "target": "gguf",
        "config": config,
    }


async def test_exactly_one_source_is_required(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    neither = await client.post(
        "/api/v1/exports", json={"target": "gguf", "config": {}}, headers=researcher_headers
    )
    assert neither.status_code == 422
    no_project = await client.post(
        "/api/v1/exports",
        json={"base_model_id": base_id, "target": "gguf", "config": {}},
        headers=researcher_headers,
    )
    assert no_project.status_code == 422


async def test_a_base_model_is_quantized_without_training(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    project_id = await _project(client, researcher_headers)
    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    response = await client.post(
        "/api/v1/exports",
        json=_body(base_id, project_id, quantizations=["Q8_0", "Q4_K_M"]),
        headers=researcher_headers,
    )
    assert response.status_code == 201, response.text
    job = response.json()
    assert job["base_model_id"] == base_id
    assert job["model_version_id"] is None
    # For a base model the intermediate file is BF16; the file prefix comes from the repo name.
    from app.db.session import session_scope
    from app.models.outputs import ExportJob

    async with session_scope() as session:
        row = await session.get(ExportJob, uuid.UUID(job["id"]))
        assert row is not None
        assert row.config_json["outtype"] == "bf16"
        assert row.config_json["file_prefix"] == "Qwen2.5-0.5B-Instruct"

    duplicate = await client.post(
        "/api/v1/exports",
        json=_body(base_id, project_id),
        headers=researcher_headers,
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "export_already_running"

    listed = await client.get(
        "/api/v1/exports", params={"project_id": project_id}, headers=researcher_headers
    )
    item = next(i for i in listed.json()["items"] if i["id"] == job["id"])
    assert item["model_name"]
    assert item["base_model_ref"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert item["version_no"] is None


async def test_only_gguf_from_text_generators(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    qwen = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    merged = await client.post(
        "/api/v1/exports",
        json={**_body(qwen, seeded["project_id"]), "target": "merged-safetensors"},
        headers=researcher_headers,
    )
    assert merged.status_code == 422
    assert merged.json()["code"] == "base_export_target_unsupported"

    embedder = await _catalog_id("BAAI/bge-m3")
    response = await client.post(
        "/api/v1/exports", json=_body(embedder, seeded["project_id"]), headers=researcher_headers
    )
    assert response.status_code == 422
    assert response.json()["code"] == "base_export_not_causal_lm"


async def test_iq2_needs_an_importance_matrix(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    response = await client.post(
        "/api/v1/exports",
        json=_body(base_id, seeded["project_id"], quantizations=["IQ2_XS", "Q4_K_M"]),
        headers=researcher_headers,
    )
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "gguf_imatrix_required"
    assert body["detail"]["quantizations"] == ["IQ2_XS"]


async def test_text_sources_come_from_a_ready_version_in_the_same_project(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    project_id = await _project(client, researcher_headers)
    other_project = await _project(client, researcher_headers)
    version_id = await _text_version(client, researcher_headers, project_id)

    wrong_project = await client.post(
        "/api/v1/exports",
        json=_body(
            base_id,
            other_project,
            quantizations=["IQ2_XS"],
            imatrix={"dataset_version_id": version_id, "text_field": "text"},
        ),
        headers=researcher_headers,
    )
    assert wrong_project.status_code == 404
    assert wrong_project.json()["code"] == "gguf_text_source_not_found"

    bad_chunks = await client.post(
        "/api/v1/exports",
        json=_body(base_id, project_id, imatrix={"dataset_version_id": version_id, "chunks": 0}),
        headers=researcher_headers,
    )
    assert bad_chunks.status_code == 422
    assert bad_chunks.json()["code"] == "gguf_text_source_invalid"

    ok = await client.post(
        "/api/v1/exports",
        json=_body(
            base_id,
            project_id,
            quantizations=["IQ2_XS", "Q4_K_M"],
            imatrix={"dataset_version_id": version_id, "text_field": "text", "chunks": 4},
            evaluation={"dataset_version_id": version_id, "chunks": 2, "context": 128},
        ),
        headers=researcher_headers,
    )
    assert ok.status_code == 201, ok.text


async def test_the_spec_and_the_staged_text(
    client: Any, researcher_headers: dict[str, str], tmp_path: Path
) -> None:
    from app.db.session import session_scope
    from app.models.outputs import ExportJob
    from app.services import exports as service

    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    project_id = await _project(client, researcher_headers)
    version_id = await _text_version(client, researcher_headers, project_id)
    created = await client.post(
        "/api/v1/exports",
        json=_body(
            base_id,
            project_id,
            quantizations=["Q4_K_M"],
            imatrix={"dataset_version_id": version_id, "chunks": 1, "context": 128},
        ),
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    async with session_scope() as session:
        job = await session.get(ExportJob, uuid.UUID(created.json()["id"]))
        assert job is not None
        spec = await service.build_export_spec(session, job)
        assert spec["source"] == "base_model"
        assert spec["base_model"]["hf_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
        assert spec["output_prefix"] == f"exports/base-models/{base_id}/gguf/{job.id}"
        assert "checkpoint" not in spec

        staged = await service.stage_text_sources(session, job.config_json, tmp_path)
    info = staged["imatrix"]
    text = (tmp_path / info["file"]).read_text(encoding="utf-8")
    assert text.startswith("Paragraf 0: Ankara")
    # Budget: 1 chunk x 128 tokens x 4 characters x 2 margin = about 1024 characters.
    assert 1024 <= info["chars"] < 1024 + 200
    assert info["rows"] == text.count("Paragraf ")
    assert len(info["sha256"]) == 64

    async with session_scope() as session:
        with pytest.raises(Exception) as excinfo:
            await service.stage_text_sources(
                session,
                {"imatrix": {**job.config_json["imatrix"], "text_field": "missing"}},
                tmp_path,
            )
    assert getattr(excinfo.value, "code", None) == "gguf_text_source_empty"


def test_the_schema_allows_a_base_model_source() -> None:
    from app.models.outputs import ExportJob

    table = ExportJob.__table__
    assert table.c.model_version_id.nullable is True
    assert table.c.base_model_id.nullable is True
    constraints = {c.name for c in table.constraints}
    assert "ck_export_jobs_one_source" in constraints


def test_revision_is_in_the_single_chain() -> None:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    backend = Path(__file__).resolve().parents[1]
    config = Config(str(backend / "alembic.ini"))
    config.set_main_option("script_location", str(backend / "alembic"))
    script = ScriptDirectory.from_config(config)
    heads = script.get_heads()
    assert len(heads) == 1
    assert "0041_export_from_base_model" in {rev.revision for rev in script.walk_revisions()}


async def test_files_of_a_base_model_export_are_downloaded_through_the_export(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    """A versionless export's file is downloaded via the export endpoint; other paths are refused."""
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.outputs import Artifact
    from app.services import storage

    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    project_id = await _project(client, researcher_headers)
    created = await client.post(
        "/api/v1/exports", json=_body(base_id, project_id), headers=researcher_headers
    )
    job_id = created.json()["id"]
    key = f"exports/base-models/{base_id}/gguf/{job_id}/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    await storage.put_bytes(settings.s3_bucket_exports, key, b"GGUF")
    async with session_scope() as session:
        session.add(
            Artifact(
                export_job_id=uuid.UUID(job_id),
                type="gguf",
                name=key.rsplit("/", 1)[-1],
                s3_key=key,
                bucket=settings.s3_bucket_exports,
                size_bytes=4,
            )
        )

    ok = await client.get(
        f"/api/v1/exports/{job_id}/download-url", params={"path": key}, headers=researcher_headers
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["filename"] == "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    assert ok.json()["size_bytes"] == 4

    other = await client.get(
        f"/api/v1/exports/{job_id}/download-url",
        params={"path": "exports/someone-else/model.gguf"},
        headers=researcher_headers,
    )
    assert other.status_code == 404
    assert other.json()["code"] == "file_not_in_export"


async def _completed_gguf(
    base_id: str, project_id: str, *, quality: dict[str, Any] | None = None
) -> str:
    """Record a completed GGUF export (with its files and quality measurement)."""
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.outputs import Artifact, ExportJob

    async with session_scope() as session:
        job = ExportJob(
            project_id=uuid.UUID(project_id),
            base_model_id=uuid.UUID(base_id),
            target="gguf",
            status="completed",
            requires_gpu=False,
            config_json={"file_prefix": "Akort-Qwen2.5-0.5B", "quantizations": ["Q4_K_M"]},
            tool_versions_json={"llama_cpp_commit": "94f0743ebdf0"},
            quality_json=quality
            or {
                "reference": {"type": "BF16", "ppl": 35.96},
                "source": {"hf_id": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7ae5576"},
                "imatrix": {"chunks": 16, "context": 512, "rows": 13, "sha256": "a" * 64},
                "evaluation": {"chunks": 8, "context": 512, "rows": 7, "sha256": "b" * 64},
                "quantizations": {
                    "Q4_K_M": {"size_bytes": 397_814_048, "kld_mean": 0.056558, "same_top_p": 85.6}
                },
            },
        )
        session.add(job)
        await session.flush()
        prefix = f"exports/base-models/{base_id}/gguf/{job.id}"
        for name, kind, size in (
            ("LICENSE", "license", 11_343),
            ("Akort-Qwen2.5-0.5B.imatrix.gguf", "imatrix", 2_039_008),
            ("Akort-Qwen2.5-0.5B-Q4_K_M.gguf", "gguf", 397_814_048),
            ("Akort-Qwen2.5-0.5B.quality.json", "quality-report", 1_772),
        ):
            session.add(
                Artifact(
                    export_job_id=job.id,
                    type=kind,
                    name=name,
                    s3_key=f"{prefix}/{name}",
                    bucket=settings.s3_bucket_exports,
                    size_bytes=size,
                )
            )
        return str(job.id)


async def test_the_card_draft_warns_when_the_saved_reference_does_not_hold(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """Gemma 4 12B on raw Turkish text: the stored reference gave 106.3 instead of 127.7."""
    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    project_id = await _project(client, admin_headers)
    quality = {
        "reference": {"type": "BF16", "ppl": 127.6654},
        "evaluation": {"chunks": 10, "context": 512, "rows": 75, "sha256": "e" * 64},
        "quantizations": {
            "Q4_K_M": {"size_bytes": 397_814_048, "kld_mean": 0.683639, "same_top_p": 76.4}
        },
        "reference_check": {
            "ppl": 127.6654,
            "stored_ppl": 106.2617,
            "gap": -0.1677,
            "consistent": False,
        },
        "comparisons": {
            "unsloth/gemma-4-12B-it-GGUF/gemma-4-12B-it-Q4_K_M.gguf": {
                "repo_id": "unsloth/gemma-4-12B-it-GGUF",
                "file": "gemma-4-12B-it-Q4_K_M.gguf",
                "revision": "abc1234",
                "size_bytes": 7_300_000_000,
                "kld_mean": 0.512345,
                "same_top_p": 79.1,
            },
            "someone/Other-GGUF/other.gguf": {
                "repo_id": "someone/Other-GGUF",
                "file": "other.gguf",
                "error": "It could not be measured against the reference.",
            },
        },
    }
    source_id = await _completed_gguf(base_id, project_id, quality=quality)
    draft = await client.get(f"/api/v1/exports/{source_id}/hub-card-draft", headers=admin_headers)
    assert draft.status_code == 200, draft.text
    card = draft.json()["markdown"]
    assert "Note on this text" in card
    assert "106.262 instead of 127.665 (-17 %)" in card
    assert "### Other GGUF releases on the same text" in card
    assert (
        "| [unsloth/gemma-4-12B-it-GGUF/gemma-4-12B-it-Q4_K_M.gguf](https://huggingface.co/"
        "unsloth/gemma-4-12B-it-GGUF/blob/abc1234/gemma-4-12B-it-Q4_K_M.gguf) | 7.30 GB | "
        "0.5123 | 79.1 % |"
    ) in card
    assert "other.gguf) | — | not measured | — |" in card


async def test_a_finished_gguf_series_gets_a_card_draft_and_can_be_published(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import exports as service

    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    project_id = await _project(client, admin_headers)
    source_id = await _completed_gguf(base_id, project_id)

    draft = await client.get(
        f"/api/v1/exports/{source_id}/hub-card-draft",
        params={"repo_id": "someone/Akort-Qwen2.5-0.5B-GGUF"},
        headers=admin_headers,
    )
    assert draft.status_code == 200, draft.text
    card = draft.json()["markdown"]
    assert "base_model: Qwen/Qwen2.5-0.5B-Instruct" in card
    assert "base_model_relation: quantized" in card
    assert "license_link: LICENSE" in card
    assert "| [Akort-Qwen2.5-0.5B-Q4_K_M.gguf](./Akort-Qwen2.5-0.5B-Q4_K_M.gguf) | Q4_K_M |" in card
    assert "0.0566" in card and "85.6 %" in card
    assert "## Importance matrix" in card and "(revision `7ae5576`)" in card
    assert "ollama run hf.co/someone/Akort-Qwen2.5-0.5B-GGUF:Q4_K_M" in card
    assert "Before publishing" in card

    body = {
        "base_model_id": base_id,
        "project_id": project_id,
        "target": "huggingface-hub",
        "config": {
            "repo_id": "someone/Akort-Qwen2.5-0.5B-GGUF",
            "source_export_id": source_id,
            "model_card": card,
            "private": False,
            "gated": True,
        },
    }
    no_token = await client.post("/api/v1/exports", json=body, headers=admin_headers)
    assert no_token.status_code == 409
    assert no_token.json()["code"] == "hf_publish_token_missing"

    async def configured() -> bool:
        return True

    monkeypatch.setattr(service, "hf_publish_token_configured", configured)
    no_card = await client.post(
        "/api/v1/exports",
        json={**body, "config": {**body["config"], "model_card": "  "}},
        headers=admin_headers,
    )
    assert no_card.status_code == 422
    assert no_card.json()["code"] == "hub_model_card_required"

    other_model = await client.post(
        "/api/v1/exports",
        json={**body, "base_model_id": await _catalog_id("Qwen/Qwen2.5-1.5B-Instruct")},
        headers=admin_headers,
    )
    assert other_model.status_code == 404
    assert other_model.json()["code"] == "hub_source_export_not_found"

    created = await client.post("/api/v1/exports", json=body, headers=admin_headers)
    assert created.status_code == 201, created.text

    from app.db.session import session_scope
    from app.models.outputs import ExportJob

    async with session_scope() as session:
        job = await session.get(ExportJob, uuid.UUID(created.json()["id"]))
        assert job is not None
        assert job.config_json["gated"] is True
        assert job.config_json["source"] == "gguf"
        spec = await service.build_export_spec(session, job)
    assert spec["model_card"] == card.strip()
    assert spec["source_prefix"].endswith(f"/gguf/{source_id}")
    assert [f["name"] for f in spec["source_files"]] == [
        "LICENSE",
        "Akort-Qwen2.5-0.5B.imatrix.gguf",
        "Akort-Qwen2.5-0.5B-Q4_K_M.gguf",
        "Akort-Qwen2.5-0.5B.quality.json",
    ]

    # A researcher cannot publish (`export:publish`: maintainer, owner, admin).
    researcher_project = await _project(client, researcher_headers)
    denied = await client.post(
        "/api/v1/exports",
        json={**body, "project_id": researcher_project},
        headers=researcher_headers,
    )
    assert denied.status_code in (403, 404)


async def test_a_card_draft_needs_a_finished_base_model_gguf(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    project_id = await _project(client, researcher_headers)
    created = await client.post(
        "/api/v1/exports", json=_body(base_id, project_id), headers=researcher_headers
    )
    draft = await client.get(
        f"/api/v1/exports/{created.json()['id']}/hub-card-draft", headers=researcher_headers
    )
    assert draft.status_code == 409
    assert draft.json()["code"] == "hub_card_not_available"


async def test_a_large_model_is_built_in_parts(
    client: Any,
    researcher_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings

    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    project_id = await _project(client, researcher_headers)

    released_alone = await client.post(
        "/api/v1/exports",
        json=_body(base_id, project_id, release_series=True),
        headers=researcher_headers,
    )
    assert released_alone.status_code == 422
    assert released_alone.json()["code"] == "gguf_series_release_needs_keep"

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    monkeypatch.setattr(settings, "training_hf_cache_volume", "")
    no_cache = await client.post(
        "/api/v1/exports",
        json=_body(base_id, project_id, keep_series=True),
        headers=researcher_headers,
    )
    assert no_cache.status_code == 422
    assert no_cache.json()["code"] == "gguf_series_needs_shared_cache"

    monkeypatch.setattr(settings, "training_hf_cache_volume", "akort_hf-cache")
    part = await client.post(
        "/api/v1/exports",
        json=_body(base_id, project_id, quantizations=["Q8_0", "Q4_K_M"], keep_series=True),
        headers=researcher_headers,
    )
    assert part.status_code == 201, part.text
    detail = await client.get(f"/api/v1/exports/{part.json()['id']}", headers=researcher_headers)
    assert detail.json()["config_json"]["keep_series"] is True
    assert detail.json()["config_json"]["release_series"] is False


async def test_a_part_of_a_series_is_added_to_the_published_repository(
    client: Any,
    admin_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import exports as service
    from app.services import hub_series

    base_id = await _catalog_id("Qwen/Qwen2.5-0.5B-Instruct")
    project_id = await _project(client, admin_headers)
    source_id = await _completed_gguf(base_id, project_id)
    repo = "someone/Akort-Qwen2.5-0.5B-GGUF"
    asked: list[str] = []

    async def published(repo_id: str) -> dict[str, Any]:
        asked.append(repo_id)
        return {
            "files": {
                "Akort-Qwen2.5-0.5B-Q8_0.gguf": 531_000_000,
                "Akort-Qwen2.5-0.5B.imatrix.gguf": 1_000_000,
                "Akort-Qwen2.5-0.5B.quality.json": 1_200,
                "LICENSE": 11_000,
            },
            "quality": {"quantizations": {"Q8_0": {"kld_mean": 0.0021, "same_top_p": 97.25}}},
        }

    monkeypatch.setattr(hub_series, "existing_series", published)
    draft = await client.get(
        f"/api/v1/exports/{source_id}/hub-card-draft",
        params={"repo_id": repo, "append": "true"},
        headers=admin_headers,
    )
    assert draft.status_code == 200, draft.text
    assert asked == [repo]
    card = draft.json()["markdown"]
    # The part already published and this one are both in the table, largest first.
    q8 = card.index(
        "| [Akort-Qwen2.5-0.5B-Q8_0.gguf](./Akort-Qwen2.5-0.5B-Q8_0.gguf) | Q8_0 | 0.53 GB"
    )
    q4 = card.index(
        "| [Akort-Qwen2.5-0.5B-Q4_K_M.gguf](./Akort-Qwen2.5-0.5B-Q4_K_M.gguf) | Q4_K_M |"
    )
    assert q8 < q4
    assert "0.0021" in card and "97.2 %" in card
    assert "imatrix.gguf" not in card.split("## Files", 1)[1].split("Also in the repository")[0]

    # Without `append` the repository is not read.
    plain = await client.get(
        f"/api/v1/exports/{source_id}/hub-card-draft",
        params={"repo_id": repo},
        headers=admin_headers,
    )
    assert plain.status_code == 200 and asked == [repo]
    bad = await client.get(
        f"/api/v1/exports/{source_id}/hub-card-draft",
        params={"repo_id": "no-slash", "append": "true"},
        headers=admin_headers,
    )
    assert bad.status_code == 422

    async def configured() -> bool:
        return True

    monkeypatch.setattr(service, "hf_publish_token_configured", configured)
    body = {
        "base_model_id": base_id,
        "project_id": project_id,
        "target": "huggingface-hub",
        "config": {
            "repo_id": repo,
            "source_export_id": source_id,
            "model_card": card,
            "private": True,
            "append": "yes",
        },
    }
    wrong = await client.post("/api/v1/exports", json=body, headers=admin_headers)
    assert wrong.status_code == 422
    assert wrong.json()["code"] == "invalid_publish_config"
    body["config"]["append"] = True
    created = await client.post("/api/v1/exports", json=body, headers=admin_headers)
    assert created.status_code == 201, created.text
    detail = await client.get(f"/api/v1/exports/{created.json()['id']}", headers=admin_headers)
    assert detail.json()["config_json"]["append"] is True
