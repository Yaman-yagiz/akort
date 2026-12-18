"""Access to a gated repository is checked before a session or training starts.

Found in a live test: although the saved token could not access Meta's Llama 3.2
repository, the Llama session was queued and failed during the download; the user
only saw "motor hazir olmadan kapandi".
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker

TOKEN = "hf_" + "x" * 34


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stands in for the HEAD request to the Hub: the test controls result and call count."""
    from app.services import hf_import

    state: dict[str, Any] = {"result": False, "calls": 0}

    def fake(repo_id: str, token: str) -> bool | None:
        state["calls"] += 1
        return state["result"]

    monkeypatch.setattr(hf_import, "_probe_access", fake)
    monkeypatch.setattr(hf_import, "_access_cache", {})
    return state


async def test_no_token_is_reported_without_asking_the_hub(probe: dict[str, Any]) -> None:
    from app.services import hf_import

    error = await hf_import.gated_access_error("meta-llama/Llama-3.2-1B-Instruct", None)
    assert error is not None and error.code == "gated_repo"
    assert probe["calls"] == 0


async def test_a_denied_repo_is_remembered_for_a_while(probe: dict[str, Any]) -> None:
    from app.services import hf_import

    repo = "meta-llama/Llama-3.2-1B-Instruct"
    first = await hf_import.gated_access_error(repo, TOKEN)
    second = await hf_import.gated_access_error(repo, TOKEN)
    assert first is not None and first.code == "gated_repo_access_denied"
    assert first.detail["url"] == f"https://huggingface.co/{repo}"
    assert second is not None
    assert probe["calls"] == 1


async def test_an_unreachable_hub_never_blocks(probe: dict[str, Any]) -> None:
    from app.services import hf_import

    probe["result"] = None
    assert await hf_import.gated_access_error("google/gemma-3-1b-it", TOKEN) is None
    probe["result"] = True
    assert await hf_import.gated_access_error("google/gemma-3-1b-it", TOKEN) is None


async def _llama_id() -> str:
    import sqlalchemy as sa
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog

    async with session_scope() as session:
        row = (
            await session.execute(
                sa.select(BaseModelCatalog).where(BaseModelCatalog.key == "llama-3.2-1b-instruct")
            )
        ).scalar_one()
        assert row.requires_hf_token
        return str(row.id)


@pytest.mark.integration
@requires_docker
async def test_a_session_on_a_denied_repo_is_refused_before_queueing(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    probe: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.v1 import inference as api
    from app.core.config import settings
    from app.services import credentials

    monkeypatch.setattr(settings, "compute_provider", "local-process")
    queued: list[str] = []

    async def fake_enqueue(function: str, *args: Any, **kwargs: Any) -> str:
        queued.append(function)
        return "test"

    async def token() -> str:
        return TOKEN

    monkeypatch.setattr(api, "enqueue", fake_enqueue)
    monkeypatch.setattr(credentials, "get_hf_token", token)
    body = {
        "project_id": str(seeded["project_id"]),
        "name": f"llama-{uuid.uuid4().hex[:4]}",
        "base_model_id": await _llama_id(),
    }
    refused = await client.post("/api/v1/inference/sessions", json=body, headers=researcher_headers)
    assert refused.status_code == 409, refused.text
    assert refused.json()["code"] == "gated_repo_access_denied"
    assert queued == []

    from app.services import hf_import

    probe["result"] = True
    monkeypatch.setattr(hf_import, "_access_cache", {})
    accepted = await client.post(
        "/api/v1/inference/sessions",
        json={**body, "name": f"llama-{uuid.uuid4().hex[:4]}"},
        headers=researcher_headers,
    )
    assert accepted.status_code == 201, accepted.text
    await client.post(
        f"/api/v1/inference/sessions/{accepted.json()['id']}/stop", headers=researcher_headers
    )


@pytest.mark.integration
@requires_docker
async def test_training_preflight_names_the_denied_repo(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    probe: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import training_jobs

    from .test_api_training import _ready_dataset

    async def configured() -> bool:
        return True

    async def token() -> str:
        return TOKEN

    monkeypatch.setattr(training_jobs, "hf_token_configured", configured)
    monkeypatch.setattr(training_jobs, "get_hf_token", token)
    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    response = await client.post(
        "/api/v1/training/preflight",
        json={
            "project_id": project_id,
            "template_key": "llm-sft-lora",
            "config": {"quantization": "none", "max_seq_length": 128},
            "dataset_version_id": version_id,
            "base_model_id": await _llama_id(),
        },
        headers=researcher_headers,
    )
    body = response.json()
    issue = next(i for i in body["issues"] if i["code"] == "gated_repo_access_denied")
    assert issue["severity"] == "error" and issue["field"] == "base_model_id"
    assert issue["detail"]["url"] == "https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct"
    assert body["can_queue"] is False
