"""API contract of the new training form and the dataset creation flow.

The dead ends from the UX research (R6, R7, R20, R23), with a real server and
database:

- Preflight issues carry a structured `fix` patch; the UI applies it with one click.
- Defaults are computed ON THE SERVER from the node's capabilities.
- The base model list is filtered by task in SQL; `total` stays correct.
- The "verified on this machine" claim is computed at read time.
- The dataset format is detected from the file's first lines.
- The duration estimate only comes from measured runs.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


class StubNode:
    """The node that will take the job; only the fields preflight reads."""

    def __init__(self, backend: str, gpu_model: str | None) -> None:
        self.id = uuid.uuid4()
        self.backend = backend
        self.gpu_model = gpu_model


def _use_node(monkeypatch: pytest.MonkeyPatch, node: StubNode | None) -> None:
    async def fake_current_node(_session: Any) -> StubNode | None:
        return node

    from app.services import nodes, training_jobs

    monkeypatch.setattr(training_jobs, "_current_node", fake_current_node)
    monkeypatch.setattr(nodes, "current_node", fake_current_node)


async def _base_model_id(key: str) -> str:
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as db_session:
        row = (
            await db_session.execute(select(BaseModelCatalog).where(BaseModelCatalog.key == key))
        ).scalar_one()
        return str(row.id)


async def _ready_dataset(
    client: Any, headers: dict[str, str], project_id: str, dataset_format: str, rows: list[Any]
) -> str:
    from app.services.dataset_pipeline import process_version

    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"form-{uuid.uuid4().hex[:6]}",
            "modality": "text",
            "task_type": "llm-sft",
            "dataset_format": dataset_format,
            "classification": "internal",
        },
        headers=headers,
    )
    assert created.status_code == 201, created.text
    version_id = created.json()["latest_version"]["id"]
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("d.jsonl", content.encode(), "application/x-ndjson")},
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


def _issues(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {issue["code"]: issue for issue in body["issues"]}


# --- Preflight patches ----------------------------------------------------


async def test_bitsandbytes_issue_carries_an_applicable_fix(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default QLoRA fails on MPS; once the patch is applied the same issue is gone."""
    _use_node(monkeypatch, StubNode("mps", "Apple Test"))
    model_id = await _base_model_id("qwen2.5-0.5b-instruct")
    request = {
        "project_id": str(seeded["project_id"]),
        "template_key": "llm-sft-lora",
        "config": {"quantization": "4bit-nf4", "optim": "paged_adamw_8bit"},
        "base_model_id": model_id,
    }

    body = (
        await client.post("/api/v1/training/preflight", json=request, headers=researcher_headers)
    ).json()
    issue = _issues(body)["bitsandbytes_unavailable"]
    assert issue["fix"] == {"quantization": "none", "optim": "adamw_torch"}
    assert body["hardware"] == {
        "backend": "mps",
        "gpu_model": "Apple Test",
        "supports_bitsandbytes": False,
    }

    fixed = {**request, "config": {**request["config"], **issue["fix"]}}
    body = (
        await client.post("/api/v1/training/preflight", json=fixed, headers=researcher_headers)
    ).json()
    assert "bitsandbytes_unavailable" not in _issues(body)
    # On MPS the "switch to 4-bit" suggestion cannot be applied; it must not be in the list.
    codes = {s["code"] for s in body["vram"].get("suggestions", [])}
    assert "use_4bit" not in codes
    assert "use_paged_optimizer" not in codes


async def test_quantized_only_model_gets_no_misleading_fix(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a model that only supports NF4, the 'none' patch leads to a second error."""
    _use_node(monkeypatch, StubNode("mps", "Apple Test"))
    body = (
        await client.post(
            "/api/v1/training/preflight",
            json={
                "project_id": str(seeded["project_id"]),
                "template_key": "llm-sft-lora",
                "config": {"quantization": "4bit-nf4", "optim": "adamw_torch"},
                "base_model_id": await _base_model_id("mistral-7b-instruct-v0.3"),
            },
            headers=researcher_headers,
        )
    ).json()
    issue = _issues(body)["bitsandbytes_unavailable"]
    assert issue["fix"] is None
    assert "a smaller model" in issue["message"]


async def test_missing_selections_have_no_fix(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    body = (
        await client.post(
            "/api/v1/training/preflight",
            json={"project_id": str(seeded["project_id"]), "template_key": "llm-sft-lora"},
            headers=researcher_headers,
        )
    ).json()
    issues = _issues(body)
    assert issues["dataset_required"]["fix"] is None
    assert issues["base_model_required"]["fix"] is None
    # Without a base model no duration is invented. (Hardware info is not
    # tested here: if a node saved by earlier tests exists it comes back filled;
    # that made this test's result depend on test ORDER.)
    assert body["duration_estimate"]["measured"] is False


async def test_dataset_format_in_config_must_match_the_dataset(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A `messages` dataset + the default `instruction` config would be read wrong."""
    project_id = str(seeded["project_id"])
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"Soru numarasi {i} nedir?"},
                {"role": "assistant", "content": f"Bu {i}. sorunun yanitidir."},
            ]
        }
        for i in range(30)
    ]
    version_id = await _ready_dataset(client, researcher_headers, project_id, "messages", rows)
    request = {
        "project_id": project_id,
        "template_key": "llm-sft-lora",
        "config": {"dataset_format": "instruction"},
        "dataset_version_id": version_id,
    }
    body = (
        await client.post("/api/v1/training/preflight", json=request, headers=researcher_headers)
    ).json()
    issue = _issues(body)["dataset_format_config_mismatch"]
    assert issue["severity"] == "error"
    assert issue["fix"] == {"dataset_format": "messages"}

    request["config"] = issue["fix"]
    body = (
        await client.post("/api/v1/training/preflight", json=request, headers=researcher_headers)
    ).json()
    assert "dataset_format_config_mismatch" not in _issues(body)
    assert body["estimated_total_steps"]


# --- Defaults by hardware -------------------------------------------------


async def test_template_defaults_follow_the_node(
    client: Any, researcher_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_node(monkeypatch, StubNode("mps", "Apple Test"))
    templates = {
        item["key"]: item
        for item in (await client.get("/api/v1/templates", headers=researcher_headers)).json()
    }
    sft = templates["llm-sft-lora"]
    properties = sft["config_schema"]["properties"]
    assert properties["quantization"]["default"] == "none"
    assert properties["optim"]["default"] == "adamw_torch"
    assert sft["hardware_defaults"]["overrides"] == {
        "quantization": "none",
        "optim": "adamw_torch",
    }
    assert templates["text-classification"]["hardware_defaults"] == {}

    _use_node(monkeypatch, StubNode("cuda", "NVIDIA Test"))
    templates = {
        item["key"]: item
        for item in (await client.get("/api/v1/templates", headers=researcher_headers)).json()
    }
    assert (
        templates["llm-sft-lora"]["config_schema"]["properties"]["quantization"]["default"]
        == "auto"
    )
    assert templates["llm-sft-lora"]["hardware_defaults"] == {}


async def test_omitted_fields_get_the_same_node_defaults_as_templates(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While `/templates` showed `quantization=none` on MPS, run-preview/preflight with an
    incomplete config took the schema default (4-bit): an API client failed on the first
    try on a node without bitsandbytes. A field that is sent is an explicit choice and
    does not change."""
    _use_node(monkeypatch, StubNode("mps", "Apple Test"))
    body = {"project_id": str(seeded["project_id"]), "template_key": "llm-sft-lora"}

    preview = await client.post(
        "/api/v1/training/run-preview", json={**body, "config": {}}, headers=researcher_headers
    )
    assert preview.status_code == 200, preview.text
    resolved = preview.json()["config_json"]["config"]
    assert resolved["quantization"] == "none"
    assert resolved["optim"] == "adamw_torch"

    explicit = await client.post(
        "/api/v1/training/run-preview",
        json={**body, "config": {"quantization": "4bit-nf4"}},
        headers=researcher_headers,
    )
    assert explicit.json()["config_json"]["config"]["quantization"] == "4bit-nf4"

    omitted = await client.post(
        "/api/v1/training/preflight", json={**body, "config": {}}, headers=researcher_headers
    )
    assert omitted.status_code == 200, omitted.text
    codes = {issue["code"] for issue in omitted.json()["issues"]}
    assert "bitsandbytes_unavailable" not in codes
    assert omitted.json()["resolved_config"]["quantization"] == "none"

    chosen = await client.post(
        "/api/v1/training/preflight",
        json={**body, "config": {"quantization": "4bit-nf4"}},
        headers=researcher_headers,
    )
    assert chosen.json()["resolved_config"]["quantization"] == "4bit-nf4"


# --- Base model catalog ----------------------------------------------------


async def test_task_filter_happens_before_paging(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    body = (
        await client.get(
            "/api/v1/base-models?modality=text&task_type=llm-preference&limit=100",
            headers=researcher_headers,
        )
    ).json()
    keys = {item["key"] for item in body["items"]}
    assert body["total"] == len(body["items"])
    assert all("llm-preference" in item["task_types"] for item in body["items"])
    # Causal language models are listed for preference optimization too.
    assert "qwen2.5-0.5b-instruct" in keys
    assert "bert-base-turkish-cased" not in keys


async def test_verification_claim_is_computed_for_this_machine(
    client: Any, researcher_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verification measured on another machine is not presented as "on this GPU"."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "gpu_name", "Apple Test Accelerator")
    body = (
        await client.get("/api/v1/base-models?modality=text&limit=100", headers=researcher_headers)
    ).json()
    qwen = next(item for item in body["items"] if item["key"] == "qwen2.5-0.5b-instruct")
    assert qwen["is_verified"] is True
    assert qwen["verified_gpu_model"]
    assert qwen["is_verified_on_this_gpu"] is False

    verified = (
        await client.get(
            "/api/v1/base-models?modality=text&verified_only=true", headers=researcher_headers
        )
    ).json()
    assert verified["total"] == 0

    detail = (
        await client.get(f"/api/v1/base-models/{qwen['id']}", headers=researcher_headers)
    ).json()
    assert detail["is_verified_on_this_gpu"] is False

    monkeypatch.setattr(settings, "gpu_name", qwen["verified_gpu_model"])
    body = (
        await client.get("/api/v1/base-models?modality=text&limit=100", headers=researcher_headers)
    ).json()
    qwen = next(item for item in body["items"] if item["key"] == "qwen2.5-0.5b-instruct")
    assert qwen["is_verified_on_this_gpu"] is True


# --- Dataset formats -------------------------------------------------------


async def test_dataset_format_catalog_detection_and_sample(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    catalog = (await client.get("/api/v1/dataset-formats", headers=researcher_headers)).json()
    by_format = {item["format"]: item for item in catalog}
    assert len(by_format) == 13
    assert by_format["preference"]["templates"][0]["key"] == "llm-orpo-lora"

    sample = '{"prompt": "Soru nedir?", "chosen": "Iyi yanit", "rejected": "Kotu yanit"}'
    detected = (
        await client.post(
            "/api/v1/dataset-formats/detect", json={"sample": sample}, headers=researcher_headers
        )
    ).json()
    assert detected["detected"] == "preference"
    assert detected["preview"][0]["prompt"] == "Soru nedir?"

    if by_format["instruction"]["sample_available"]:
        response = await client.get(
            "/api/v1/dataset-formats/instruction/sample", headers=researcher_headers
        )
        assert response.status_code == 200
        assert "attachment" in response.headers["content-disposition"]
        first = json.loads(response.text.splitlines()[0])
        assert {"instruction", "output"} <= set(first)

    missing = await client.get("/api/v1/dataset-formats/yok/sample", headers=researcher_headers)
    assert missing.status_code == 404


async def test_format_endpoints_require_authentication(client: Any) -> None:
    assert (await client.get("/api/v1/dataset-formats")).status_code == 401
    assert (
        await client.post("/api/v1/dataset-formats/detect", json={"sample": "{}"})
    ).status_code == 401


# --- Measurement-based duration --------------------------------------------


async def test_duration_comes_only_from_measured_runs(seeded: dict[str, Any]) -> None:
    from app.db.session import session_scope
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from app.models.training import TrainingJob, TrainingRun
    from app.services.duration_estimate import estimate_duration
    from sqlalchemy import select

    gpu = f"Test GPU {uuid.uuid4().hex[:6]}"
    model_id = uuid.UUID(await _base_model_id("qwen2.5-0.5b-instruct"))
    config = {
        "max_seq_length": 512,
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "quantization": "none",
        "gradient_checkpointing": True,
    }
    async with session_scope() as db_session:
        provider = (await db_session.execute(select(ComputeProviderRecord))).scalars().first()
        assert provider is not None
        node = ComputeNode(provider_id=provider.id, hostname=f"n-{gpu}", gpu_model=gpu)
        db_session.add(node)
        await db_session.flush()
        stub = StubNode("mps", gpu)

        before = await estimate_duration(
            db_session,
            template_key="llm-sft-lora",
            base_model_id=model_id,
            total_steps=100,
            config=config,
            node=stub,
        )
        assert before["measured"] is False
        assert before["reason"] == "no_history"

        for rate, status, is_mock in (
            (2.0, "completed", False),
            (9.0, "failed", False),
            (9.0, "completed", True),
        ):
            job = TrainingJob(
                project_id=seeded["project_id"],
                name=f"hist-{uuid.uuid4().hex[:6]}",
                template_key="llm-sft-lora",
                config_json=config,
                status=status,
                base_model_id=model_id,
                node_id=node.id,
                is_mock=is_mock,
            )
            db_session.add(job)
            await db_session.flush()
            db_session.add(
                TrainingRun(
                    job_id=job.id,
                    project_id=seeded["project_id"],
                    throughput_json={"steps_per_sec": rate},
                    duration_seconds=80,
                    total_steps=100,
                    is_mock=is_mock,
                )
            )
        await db_session.flush()

        after = await estimate_duration(
            db_session,
            template_key="llm-sft-lora",
            base_model_id=model_id,
            total_steps=100,
            config=config,
            node=stub,
        )
        # Failed and mock runs are not counted.
        assert after["measured"] is True
        assert after["n"] == 1
        assert after["steps_per_second"] == 2.0
        assert after["seconds_p50"] == 50 + 30
        assert after["basis"]["gpu_model"] == gpu

        other_hardware = await estimate_duration(
            db_session,
            template_key="llm-sft-lora",
            base_model_id=model_id,
            total_steps=100,
            config=config,
            node=StubNode("cuda", "Baska GPU"),
        )
        assert other_hardware["measured"] is False
        await db_session.rollback()
