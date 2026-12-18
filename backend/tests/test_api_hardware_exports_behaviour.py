"""Make-or-buy calculation, reference cloud prices and the export target catalog.

Make-or-buy numbers are compared with hand-calculated values (not with the service
itself). The measured speed comes from the platform's own completed, non-mock
runs on THIS card. The export catalog must match the targets creation accepts:
a target listed as `available: false` is rejected at creation too.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import login, requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

# By hand: 1000 tokens/s, 50M tokens a month, price 2000 / 24 months, 0.2/kWh, 300 W.
#   hours = 50e6 / 3.6e6 = 13.889      depreciation = 83.33   marginal = 0.3 x 0.2 = 0.06
#   electricity = 13.889 x 0.06 = 0.83   total = 84.17         1M tokens = 84.17 / 50
BASE_INPUT = {
    "tokens_per_month": 50_000_000,
    "hardware_price": 2000,
    "amortization_months": 24,
    "electricity_price_per_kwh": 0.2,
}


async def _make_or_buy(client: Any, headers: dict[str, str], **payload: Any) -> Any:
    return await client.post(
        "/api/v1/hardware/make-or-buy", json={**BASE_INPUT, **payload}, headers=headers
    )


# --- GET /hardware/cloud-options ------------------------------------------------------


async def test_cloud_options_are_the_dated_reference_prices(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    from app.services.make_or_buy import CLOUD_OPTIONS

    response = await client.get("/api/v1/hardware/cloud-options", headers=researcher_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [row["key"] for row in body] == [option.key for option in CLOUD_OPTIONS]
    for row, option in zip(body, CLOUD_OPTIONS, strict=True):
        assert row == {
            "key": option.key,
            "name": option.name,
            "kind": option.kind,
            "price": option.price,
            "note": option.note,
            "as_of": option.as_of,
        }
    assert {row["kind"] for row in body} == {"per_hour", "per_token"}
    assert all(row["as_of"] and row["price"] > 0 for row in body)
    assert (await client.get("/api/v1/hardware/cloud-options")).status_code == 401


async def test_the_comparison_uses_exactly_the_listed_cloud_options(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    listed = (await client.get("/api/v1/hardware/cloud-options", headers=researcher_headers)).json()
    response = await _make_or_buy(
        client, researcher_headers, tokens_per_second_override=1000, power_watts=300
    )
    assert response.status_code == 200, response.text
    compared = response.json()["cloud"]
    assert [(c["key"], c["kind"], c["price"], c["as_of"]) for c in compared] == [
        (o["key"], o["kind"], o["price"], o["as_of"]) for o in listed
    ]


# --- POST /hardware/make-or-buy -------------------------------------------------------


async def test_make_or_buy_numbers_match_a_hand_calculation(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await _make_or_buy(
        client, researcher_headers, tokens_per_second_override=1000, power_watts=300
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["currency"] == "USD"
    assert body["measured"] == {
        "tokens_per_second": 1000,
        "tokens_per_hour": 3_600_000,
        "power_watts": 300,
    }
    assert body["demand"] == {
        "tokens_per_month": 50_000_000,
        "hours_per_month": 13.9,
        "exceeds_capacity": False,
        # 3.6M tokens/hour x 730 hours x 70% practical utilization
        "practical_capacity_tokens_per_month": 1_839_600_000,
    }
    assert body["own"] == {
        "monthly_amortization": 83.33,
        "electricity_per_month": 0.83,
        "marginal_cost_per_hour": 0.06,
        "total_per_month": 84.17,
        "cost_per_million_tokens": 1.6833,
    }
    cloud = {row["key"]: row for row in body["cloud"]}
    # Hourly rent: 13.889 hours x 1.29 = 17.92; break-even 83.33 / (1.29 - 0.06) = 67.75 hours.
    a100 = cloud["a100-40gb"]
    assert a100["cloud_cost_per_hour"] == 1.29
    assert a100["cloud_cost_per_month"] == 17.92
    assert a100["delta_per_month"] == -66.25
    assert a100["own_is_cheaper"] is False
    assert a100["breakeven_hours_per_month"] == 67.8
    assert a100["breakeven_tokens_per_month"] == 243_902_439
    assert a100["breakeven_reachable"] is True
    # Per-token price: 0.48 / 1M tokens x 3.6M tokens/hour = 1.728 / hour; month = 24.00.
    together = cloud["together-lora-16b"]
    assert together["cloud_cost_per_hour"] == 1.728
    assert together["cloud_cost_per_month"] == 24.0
    assert together["delta_per_month"] == -60.17
    # 3.00 / 1M tokens: 150 a month; the own machine is cheaper at 84.17.
    assert cloud["openai-4o-mini"]["cloud_cost_per_month"] == 150.0
    assert cloud["openai-4o-mini"]["own_is_cheaper"] is True

    source = body["throughput_source"]
    assert source["overridden"] is True
    assert source["power_source"] == "user" and source["power_watts"] == 300
    assert source["power_profile"] is None
    assert body["assumptions"]["cloud_speed_is_measured"] is False


async def test_without_a_power_value_the_profile_tdp_is_used_and_named(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await _make_or_buy(
        client,
        researcher_headers,
        tokens_per_second_override=1000,
        hardware_profile="rtx-4060-8gb",
    )
    assert response.status_code == 200, response.text
    body = response.json()
    source = body["throughput_source"]
    assert source["power_source"] == "profile_tdp" and source["power_watts"] == 115.0
    assert source["power_profile"] == "NVIDIA GeForce RTX 4060 (8 GB)"
    # 0.115 kW x 0.2 = 0.023 / hour; 13.889 hours = 0.32.
    assert body["own"]["marginal_cost_per_hour"] == 0.023
    assert body["own"]["electricity_per_month"] == 0.32
    assert body["own"]["total_per_month"] == 83.65


async def test_a_profile_without_a_known_power_needs_a_typed_value(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await _make_or_buy(
        client, researcher_headers, tokens_per_second_override=1000, hardware_profile="apple-m1-8gb"
    )
    assert response.status_code == 422
    assert response.json()["code"] == "power_not_known"
    assert response.json()["detail"]["profile"] == "apple-m1-8gb"
    unknown = await _make_or_buy(
        client,
        researcher_headers,
        tokens_per_second_override=1000,
        hardware_profile="rtx-9999-1tb",
    )
    assert unknown.status_code == 404
    assert unknown.json()["code"] == "unknown_hardware_profile"


async def test_without_measured_runs_nothing_is_calculated(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    """This base model has no runs at all: no speed is invented, no calculation is made."""
    response = await _make_or_buy(
        client, researcher_headers, power_watts=300, base_model_id=str(uuid.uuid4())
    )
    assert response.status_code == 422
    assert response.json()["code"] == "throughput_not_measured"


@pytest.mark.parametrize(
    "change",
    [
        {"tokens_per_month": 0},
        {"hardware_price": -1},
        {"amortization_months": 0},
        {"amortization_months": 121},
        {"electricity_price_per_kwh": -0.1},
        {"tokens_per_second_override": 0},
        {"cloud_relative_speed": 0},
        {"cloud_relative_speed": 51},
    ],
)
async def test_invalid_make_or_buy_input_is_refused(
    client: Any, researcher_headers: dict[str, str], change: dict[str, Any]
) -> None:
    payload = {"tokens_per_second_override": 1000, "power_watts": 300, **change}
    response = await _make_or_buy(client, researcher_headers, **payload)
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "validation_error"
    field = next(iter(change))
    assert ["body", field] in [error["loc"] for error in response.json()["detail"]["errors"]]


async def _measured_runs(project_id: str, gpu_model: str) -> None:
    """Two completed runs on this card and three runs that must not be counted."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.enums import JobStatus, TrainingStage
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from app.models.training import TrainingJob, TrainingRun
    from sqlalchemy import select

    async with session_scope() as session:
        provider = (await session.execute(select(ComputeProviderRecord))).scalars().first()
        assert provider is not None
        node = ComputeNode(
            provider_id=provider.id, hostname=f"olcum-{uuid.uuid4().hex[:8]}", gpu_model=gpu_model
        )
        session.add(node)
        await session.flush()
        cases = [
            (400.0, JobStatus.COMPLETED, False, node.id),
            (800.0, JobStatus.COMPLETED, False, node.id),
            (9000.0, JobStatus.FAILED, False, node.id),  # run stopped halfway
            (9000.0, JobStatus.COMPLETED, True, node.id),  # mock run
            (9000.0, JobStatus.COMPLETED, False, None),  # other card / no node
        ]
        for tokens_per_sec, status, is_mock, node_id in cases:
            job = TrainingJob(
                project_id=uuid.UUID(project_id),
                name=f"olcum-{uuid.uuid4().hex[:6]}",
                template_key="llm-sft-lora",
                template_version="1",
                config_json={},
                status=str(status),
                stage=str(TrainingStage.DONE),
                provider_kind="local-docker",
                is_mock=is_mock,
                node_id=node_id,
                finished_at=utcnow(),
            )
            session.add(job)
            await session.flush()
            session.add(
                TrainingRun(
                    job_id=job.id,
                    project_id=uuid.UUID(project_id),
                    seed=1,
                    is_mock=is_mock,
                    throughput_json={"tokens_per_sec": tokens_per_sec},
                )
            )


async def test_the_measured_speed_is_the_median_of_this_cards_completed_runs(
    client: Any, admin_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import settings

    email = f"olcum-{uuid.uuid4().hex[:6]}@example.com"
    created = await client.post(
        "/api/v1/users",
        json={
            "email": email,
            "display_name": "Olcum",
            "password": "olcum-parola-123",
            "roles": ["researcher"],
        },
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    headers = await login(client, email, "olcum-parola-123")
    project = await client.post(
        "/api/v1/projects",
        json={"name": f"olcum-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert project.status_code == 201, project.text
    project_id = project.json()["id"]
    gpu_model = f"Test GPU {uuid.uuid4().hex[:6]}"
    await _measured_runs(project_id, gpu_model)
    monkeypatch.setattr(settings, "gpu_name", gpu_model)

    response = await _make_or_buy(client, headers, project_id=project_id, power_watts=300)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["measured"]["tokens_per_second"] == 600.0
    source = body["throughput_source"]
    assert source["measured"] is True and source["overridden"] is False
    assert source["run_count"] == 2
    assert source["min"] == 400.0 and source["max"] == 800.0
    assert source["gpu_model"] == gpu_model
    # 50M tokens / (600 x 3600) = 23.15 hours.
    assert body["demand"]["hours_per_month"] == 23.1

    # On another card these runs are not counted.
    monkeypatch.setattr(settings, "gpu_name", f"Baska GPU {uuid.uuid4().hex[:6]}")
    other = await _make_or_buy(client, headers, project_id=project_id, power_watts=300)
    assert other.status_code == 422 and other.json()["code"] == "throughput_not_measured"


async def test_another_projects_speed_needs_access_to_that_project(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    project = await client.post(
        "/api/v1/projects",
        json={"name": f"gizli-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=admin_headers,
    )
    assert project.status_code == 201, project.text
    response = await _make_or_buy(
        client,
        researcher_headers,
        project_id=project.json()["id"],
        tokens_per_second_override=1000,
        power_watts=300,
    )
    assert response.status_code == 403


# --- GET /exports/targets -------------------------------------------------------------


async def test_every_export_target_is_listed_once_with_its_real_routing(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    from app.models.enums import ExportTarget
    from app.services import exports, hub_publish

    response = await client.get("/api/v1/exports/targets", headers=researcher_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert sorted(row["target"] for row in body) == sorted(str(t) for t in ExportTarget)
    by_target = {row["target"]: row for row in body}
    for target in ExportTarget:
        row = by_target[str(target)]
        assert row["name"] and row["description"], target
        # The UI says "uses the GPU queue": same set as the one that sends the job to the GPU queue.
        assert row["requires_gpu"] is (target in exports.GPU_TARGETS), target
        if row["requires_gpu"]:
            assert exports.queue_for_target(target) == "gpu", target
    for target in ("gguf", "ollama-modelfile"):
        assert by_target[target]["options"]["quantizations"] == exports.GGUF_QUANTIZATIONS
    assert by_target["huggingface-hub"]["options"]["source"] == list(hub_publish.PUBLISH_SOURCES)
    assert (await client.get("/api/v1/exports/targets")).status_code == 401


async def test_on_the_container_provider_every_target_is_available(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    from app.core.config import settings

    assert settings.compute_provider != "local-process"
    body = (await client.get("/api/v1/exports/targets", headers=researcher_headers)).json()
    assert all(row["available"] is True for row in body)
    assert all(row["unavailable_reason"] is None for row in body)


async def test_on_the_host_a_target_marked_unavailable_is_refused_at_creation(
    client: Any,
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.models.enums import ExportTarget
    from app.services.exports import HOST_UNSUPPORTED_REASONS

    from .test_api_registry import _make_real_run

    monkeypatch.setattr(settings, "compute_provider", "local-process")
    body = (await client.get("/api/v1/exports/targets", headers=admin_headers)).json()
    unavailable = {row["target"]: row["unavailable_reason"] for row in body if not row["available"]}
    assert unavailable == {"vllm-ready": HOST_UNSUPPORTED_REASONS[ExportTarget.VLLM_READY]}

    # An LLM with an adapter: the target suits the model, only this machine cannot run
    # it. (For a classifier, `target_requires_adapter` would come first: request errors
    # are reported before machine limits.)
    created = await _make_real_run(
        seeded["project_id"],
        {"eval/f1_macro": 0.8},
        template_key="llm-sft-lora",
        task_type="llm-sft",
    )
    for target, reason in unavailable.items():
        refused = await client.post(
            "/api/v1/exports",
            json={"model_version_id": str(created["version_id"]), "target": target, "config": {}},
            headers=admin_headers,
        )
        assert refused.status_code == 422, refused.text
        assert refused.json()["code"] == "target_not_supported_on_host"
        assert refused.json()["message"] == reason
