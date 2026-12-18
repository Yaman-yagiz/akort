"""RAG API: the model reference given by the user is validated (BUG-rag-16).

`model_ref` was a free string; in live QA a HOST PATH
(`/var/folders/.../wide-1600`) was accepted as a model and loaded by the worker.
Any directory the worker could read (other projects' checkpoints, `volumes/...`)
could be loaded outside project isolation. A reference given by the user can only
be a Hugging Face repo ID; the base model in the catalog (admin-defined, may have
a `local_path`) stays allowed.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

BAD_REFS = [
    "/var/folders/g6/qa-rag-wide-x/wide-1600",
    "~/models/wide-1600",
    "../../volumes/workspaces/job-1/output",
    "sentence-transformers/../../etc",
    "file:///etc/passwd",
    "https://huggingface.co/intfloat/multilingual-e5-small",
    "C:\\models\\wide",
    "kurulus/model/alt-dizin",
    "kurulus/model ",
    "kurulus/model\n",
    "-kurulus/model",
    "kurulus/model.",
    "kurulus--x/model",
]


async def _corpus(project_id: uuid.UUID) -> uuid.UUID:
    from app.db.session import session_scope
    from app.services import rag as service

    async with session_scope() as db:
        corpus = await service.create_corpus(
            db,
            project_id=project_id,
            name=f"ref-{uuid.uuid4().hex[:8]}",
            description=None,
            rows=[{"text": "Kısa bir belge. İkinci cümle burada."}],
            text_field="text",
            chunk_size=256,
            chunk_overlap=0,
            context_fields=None,
            context_from_heading=False,
            source_dataset_version_id=None,
            user_id=None,
        )
        return corpus.id


async def _delete(corpus_id: uuid.UUID) -> None:
    from app.db.session import session_scope
    from app.models.rag import RagCorpus
    from sqlalchemy import delete

    async with session_scope() as db:
        await db.execute(delete(RagCorpus).where(RagCorpus.id == corpus_id))


@pytest.mark.parametrize("model_ref", BAD_REFS)
def test_the_validator_rejects_paths_urls_and_malformed_ids(model_ref: str) -> None:
    from app.core.errors import ValidationError
    from app.services.rag import validate_model_ref

    with pytest.raises(ValidationError) as caught:
        validate_model_ref(model_ref, field_name="model_ref")
    assert caught.value.code == "invalid_model_ref"


@pytest.mark.parametrize(
    "model_ref",
    [
        "intfloat/multilingual-e5-small",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "BAAI/bge-m3",
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "qa-yok/boyle-bir-model-yok-rag-7781",
        "user_name/model.v2",
    ],
)
def test_the_validator_accepts_hugging_face_repo_ids(model_ref: str) -> None:
    from app.services.rag import validate_model_ref

    validate_model_ref(model_ref, field_name="model_ref")
    validate_model_ref(None, field_name="model_ref")


async def test_index_with_a_host_path_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    corpus_id = await _corpus(seeded["project_id"])
    try:
        for model_ref in ("/var/folders/g6/qa-rag-wide-x/wide-1600", "file:///etc/passwd"):
            response = await client.post(
                f"/api/v1/rag/corpora/{corpus_id}/indexes",
                json={"label": f"yol-{uuid.uuid4().hex[:6]}", "model_ref": model_ref},
                headers=researcher_headers,
            )
            assert response.status_code == 422, response.text
            assert response.json()["code"] == "invalid_model_ref"
        listed = await client.get(
            f"/api/v1/rag/corpora/{corpus_id}/indexes", headers=researcher_headers
        )
        assert listed.json() == [], "a refused request must not leave an index record"

        accepted = await client.post(
            f"/api/v1/rag/corpora/{corpus_id}/indexes",
            json={"label": "e5", "model_ref": "intfloat/multilingual-e5-small"},
            headers=researcher_headers,
        )
        assert accepted.status_code == 201, accepted.text
        body = accepted.json()
        assert body["model_ref"] == "intfloat/multilingual-e5-small"
        # No measurement before the build: None, not a made-up zero.
        assert body["truncated_chunk_count"] is None and body["prefix_policy"] is None
    finally:
        await _delete(corpus_id)


async def test_catalog_model_with_a_local_path_stays_allowed(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The catalog is the admin's definition; `local_path` is not user input."""
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import delete

    key = f"yerel-gomme-{uuid.uuid4().hex[:6]}"
    async with session_scope() as db:
        base = BaseModelCatalog(
            key=key,
            display_name="Yerel gomme",
            hf_id=None,
            local_path="/models/yerel-gomme",
            family="bert",
            param_count=1000,
        )
        db.add(base)
        await db.flush()
        base_id = base.id
    corpus_id = await _corpus(seeded["project_id"])
    try:
        response = await client.post(
            f"/api/v1/rag/corpora/{corpus_id}/indexes",
            json={"label": "katalog", "base_model_id": str(base_id)},
            headers=admin_headers,
        )
        assert response.status_code == 201, response.text
        assert response.json()["model_ref"] == "/models/yerel-gomme"
    finally:
        await _delete(corpus_id)
        async with session_scope() as db:
            await db.execute(delete(BaseModelCatalog).where(BaseModelCatalog.id == base_id))


async def test_reranker_with_a_host_path_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    response = await client.post(
        "/api/v1/rag/evaluations",
        json={
            "index_id": str(uuid.uuid4()),
            "query_set_id": str(uuid.uuid4()),
            "top_k": 5,
            "reranker_model_ref": "/Users/someone/checkpoints/reranker",
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "invalid_model_ref"
    assert response.json()["detail"]["field"] == "reranker_model_ref"
