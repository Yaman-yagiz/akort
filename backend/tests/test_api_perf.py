"""BEHAVIOUR tests of the performance fixes (BUG-perf-1..5, 24-28).

Speed is not measured here (see `tests_live/test_live_perf.py` and
`scripts/e2e/api_latency.py`); here we check that the speedup did not change the
RESULT: a downsampled series keeps peaks/troughs and the last point, the telemetry
window contains the newest samples, the export yields each record once.
"""

from __future__ import annotations

import math
import uuid
from datetime import timedelta
from typing import Any

import pytest
from app.db.base import utcnow

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


# --- Helpers --------------------------------------------------------------------


async def _make_run(
    project_id: uuid.UUID, *, status: str = "running"
) -> tuple[uuid.UUID, uuid.UUID]:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"perf-{uuid.uuid4().hex[:6]}",
            template_key="text-classification",
            template_version="1",
            config_json={"seed": 42},
            status=status,
            stage="training",
            provider_kind="mock",
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        return job.id, run.id


async def _add_metrics(run_id: uuid.UUID, key: str, values: list[float], start: int = 1) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingMetric

    now = utcnow()
    async with session_scope() as session:
        session.add_all(
            TrainingMetric(
                run_id=run_id,
                step=start + index,
                epoch=None,
                key=key,
                value=value,
                ts=now + timedelta(milliseconds=index),
            )
            for index, value in enumerate(values)
        )


async def _node(hostname: str | None = None) -> uuid.UUID:
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from sqlalchemy import select

    async with session_scope() as session:
        record = (
            await session.execute(
                select(ComputeProviderRecord).where(
                    ComputeProviderRecord.kind == settings.compute_provider
                )
            )
        ).scalar_one_or_none()
        if record is None:
            record = ComputeProviderRecord(
                kind=settings.compute_provider, name=settings.compute_provider
            )
            session.add(record)
            await session.flush()
        node = ComputeNode(
            provider_id=record.id,
            hostname=hostname or f"perf-node-{uuid.uuid4().hex[:8]}",
            gpu_model="Test GPU",
            vram_total_mb=8192,
            last_heartbeat_at=utcnow(),
        )
        session.add(node)
        await session.flush()
        return node.id


async def _telemetry(node_id: uuid.UUID, run_id: uuid.UUID | None, ages_s: list[int]) -> None:
    from app.db.session import session_scope
    from app.models.training import GpuTelemetry

    now = utcnow()
    async with session_scope() as session:
        session.add_all(
            GpuTelemetry(
                node_id=node_id,
                run_id=run_id,
                ts=now - timedelta(seconds=age),
                vram_used_mb=1000 + age,
                vram_total_mb=8192,
                throttling=False,
            )
            for age in ages_s
        )


# --- Run metrics (BUG-perf-3) -------------------------------------------------


async def test_run_metrics_are_downsampled_keeping_extremes_and_the_last_point(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    _job_id, run_id = await _make_run(seeded["project_id"])
    values = [math.sin(i / 40) for i in range(5_000)]
    values[1_234] = 99.0  # loss spike
    values[3_210] = -99.0
    await _add_metrics(run_id, "train/loss", values)
    await _add_metrics(run_id, "eval/f1_macro", [0.5, 0.6, 0.7], start=1_000)

    response = await client.get(
        f"/api/v1/runs/{run_id}/metrics", params={"max_points": 100}, headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    series = {item["key"]: item for item in response.json()}

    loss = series["train/loss"]
    assert loss["total_points"] == 5_000
    assert loss["downsampled"] is True
    assert len(loss["points"]) <= 100
    kept = {(p["step"], p["value"]) for p in loss["points"]}
    assert (1_235, 99.0) in kept and (3_211, -99.0) in kept, "peaks and troughs must be kept"
    assert loss["points"][0]["step"] == 1
    assert loss["points"][-1]["step"] == 5_000, "the last point is always included"
    steps = [p["step"] for p in loss["points"]]
    assert steps == sorted(steps)

    f1 = series["eval/f1_macro"]
    assert f1["downsampled"] is False and len(f1["points"]) == 3


async def test_run_metrics_default_is_bounded(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.services.metric_sampling import DEFAULT_MAX_POINTS

    _job_id, run_id = await _make_run(seeded["project_id"])
    await _add_metrics(run_id, "train/loss", [float(i % 97) for i in range(3_000)])
    body = (await client.get(f"/api/v1/runs/{run_id}/metrics", headers=researcher_headers)).json()
    assert len(body[0]["points"]) <= DEFAULT_MAX_POINTS
    assert body[0]["total_points"] == 3_000


async def test_run_metrics_after_step_and_key_filters(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    _job_id, run_id = await _make_run(seeded["project_id"])
    await _add_metrics(run_id, "train/loss", [float(i) for i in range(50)])
    await _add_metrics(run_id, "train/lr", [0.1] * 50)

    body = (
        await client.get(
            f"/api/v1/runs/{run_id}/metrics",
            params={"after_step": 40, "keys": "train/loss"},
            headers=researcher_headers,
        )
    ).json()
    assert [item["key"] for item in body] == ["train/loss"]
    assert [p["step"] for p in body[0]["points"]] == list(range(41, 51))
    assert body[0]["total_points"] == 10


@pytest.mark.parametrize("bad", [0, 1, 1_000_000])
async def test_run_metrics_rejects_out_of_range_max_points(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], bad: int
) -> None:
    _job_id, run_id = await _make_run(seeded["project_id"])
    response = await client.get(
        f"/api/v1/runs/{run_id}/metrics", params={"max_points": bad}, headers=researcher_headers
    )
    assert response.status_code == 422


async def test_metric_rows_per_run_are_capped_without_losing_shape(seeded: dict[str, Any]) -> None:
    """`MAX_METRIC_ROWS_PER_RUN` was defined but never applied."""
    from app.db.session import session_scope
    from app.models.training import TrainingMetric
    from app.services.events import compact_run_metrics
    from sqlalchemy import func, select

    _job_id, run_id = await _make_run(seeded["project_id"])
    values = [math.cos(i / 30) for i in range(3_000)]
    values[777] = 42.0
    await _add_metrics(run_id, "train/loss", values)
    await _add_metrics(run_id, "eval/loss", [0.9, 0.8, 0.7])

    async with session_scope() as session:
        removed = await compact_run_metrics(session, run_id, limit=1_000)
    assert removed > 0

    async with session_scope() as session:
        rows = (
            await session.execute(
                select(TrainingMetric.key, TrainingMetric.step, TrainingMetric.value)
                .where(TrainingMetric.run_id == run_id)
                .order_by(TrainingMetric.key, TrainingMetric.step)
            )
        ).all()
        total = (
            await session.execute(
                select(func.count())
                .select_from(TrainingMetric)
                .where(TrainingMetric.run_id == run_id)
            )
        ).scalar_one()
    assert total <= 1_000
    loss = [(step, value) for key, step, value in rows if key == "train/loss"]
    assert loss[0][0] == 1 and loss[-1][0] == 3_000, "the first and last points must be kept"
    assert (778, 42.0) in loss, "the peak must be kept"
    assert [v for key, _s, v in rows if key == "eval/loss"] == [0.9, 0.8, 0.7]

    async with session_scope() as session:
        assert await compact_run_metrics(session, run_id, limit=1_000) == 0, "idempotent"


async def test_metric_ingest_applies_the_cap(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingMetric, TrainingRun
    from app.services import events
    from sqlalchemy import func, select

    monkeypatch.setattr(events, "MAX_METRIC_ROWS_PER_RUN", 200)
    monkeypatch.setattr(events, "METRIC_COMPACT_CHECK_EVERY", 50)
    monkeypatch.setattr(events, "MIN_METRIC_ROWS_PER_KEY", 20)
    job_id, run_id = await _make_run(seeded["project_id"])
    async with session_scope() as session:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one()
        for step in range(1, 401):
            await events.ingest_event(
                session,
                run=run,
                job=job,
                event={"type": "metric", "key": "train/loss", "value": 1 / step, "step": step},
            )
    async with session_scope() as session:
        total = (
            await session.execute(
                select(func.count())
                .select_from(TrainingMetric)
                .where(TrainingMetric.run_id == run_id)
            )
        ).scalar_one()
    assert total <= 200 + 50, f"per-run row limit not applied: {total}"


# --- Timeline (BUG-perf-26) ---------------------------------------------------


async def test_metric_events_are_not_duplicated_into_the_timeline(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.training import JobEvent, TrainingJob, TrainingMetric, TrainingRun
    from app.services.events import ingest_event
    from sqlalchemy import select

    job_id, run_id = await _make_run(seeded["project_id"])
    async with session_scope() as session:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one()
        await ingest_event(
            session, run=run, job=job, event={"type": "metric", "key": "loss", "value": 0.5}
        )
        await ingest_event(session, run=run, job=job, event={"type": "stage", "stage": "training"})

    async with session_scope() as session:
        types = list(
            (
                await session.execute(select(JobEvent.type).where(JobEvent.job_id == job_id))
            ).scalars()
        )
        metrics = list(
            (
                await session.execute(
                    select(TrainingMetric.key).where(TrainingMetric.run_id == run_id)
                )
            ).scalars()
        )
    assert metrics == ["loss"], "the metric must still be written to training_metrics"
    assert "metric" not in types, "the metric must not be written to the timeline a second time"
    assert "stage" in types


async def test_timeline_hides_legacy_metric_rows_unless_asked(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.training import JobEvent

    job_id, run_id = await _make_run(seeded["project_id"])
    now = utcnow()
    async with session_scope() as session:
        for index in range(5):
            session.add(
                JobEvent(
                    job_id=job_id, run_id=run_id, ts=now, type="metric", payload_json={"i": index}
                )
            )
        session.add(
            JobEvent(job_id=job_id, run_id=run_id, ts=now - timedelta(seconds=1), type="status")
        )

    default = (
        await client.get(
            f"/api/v1/runs/{run_id}/events", params={"limit": 3}, headers=researcher_headers
        )
    ).json()
    assert [event["type"] for event in default] == ["status"]
    only_metric = (
        await client.get(
            f"/api/v1/runs/{run_id}/events", params={"type": "metric"}, headers=researcher_headers
        )
    ).json()
    assert len(only_metric) == 5


# --- Telemetry (BUG-perf-4, BUG-perf-5) -------------------------------------------


async def test_telemetry_window_returns_the_newest_samples_in_time_order(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    _job_id, run_id = await _make_run(seeded["project_id"])
    node_id = await _node()
    await _telemetry(node_id, run_id, [300, 250, 200, 150, 100, 50, 5])

    body = (
        await client.get(
            "/api/v1/infrastructure/telemetry",
            params={"run_id": str(run_id), "minutes": 60, "limit": 3},
            headers=researcher_headers,
        )
    ).json()
    assert [row["vram_used_mb"] for row in body] == [
        1100,
        1050,
        1005,
    ], "limit must keep the NEWEST samples and the result must be in ascending time order"


async def test_telemetry_after_ts_returns_only_newer_samples(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    _job_id, run_id = await _make_run(seeded["project_id"])
    node_id = await _node()
    await _telemetry(node_id, run_id, [120, 90, 60, 30])
    first = (
        await client.get(
            "/api/v1/infrastructure/telemetry",
            params={"run_id": str(run_id), "minutes": 10},
            headers=researcher_headers,
        )
    ).json()
    assert len(first) == 4
    after = (
        await client.get(
            "/api/v1/infrastructure/telemetry",
            params={"run_id": str(run_id), "minutes": 10, "after_ts": first[1]["ts"]},
            headers=researcher_headers,
        )
    ).json()
    assert [row["ts"] for row in after] == [first[2]["ts"], first[3]["ts"]]

    by_node = (
        await client.get(
            "/api/v1/infrastructure/telemetry",
            params={"node_id": str(node_id), "minutes": 10},
            headers=researcher_headers,
        )
    ).json()
    assert len(by_node) == 4


async def test_telemetry_rejects_an_invalid_run_id(
    client: Any, viewer_headers: dict[str, str]
) -> None:
    response = await client.get(
        "/api/v1/infrastructure/telemetry", params={"run_id": "gecersiz"}, headers=viewer_headers
    )
    assert response.status_code == 422, "used to be 500 (uncaught ValueError)"


# --- Infrastructure overview and heartbeat (BUG-perf-1) --------------------------


async def test_overview_reports_the_latest_sample_per_node(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    busy = await _node()
    idle = await _node()
    await _telemetry(busy, None, [600, 60, 30])

    body = (await client.get("/api/v1/infrastructure", headers=researcher_headers)).json()
    nodes = {node["id"]: node for node in body["nodes"]}
    assert nodes[str(busy)]["telemetry"]["vram_used_mb"] == 1030
    assert nodes[str(idle)]["telemetry"] is None
    assert body["host"]["measured_at"], "the measurement time must be in the response (cache)"
    assert body["disk"]["measurements"]


async def test_overview_hides_the_seed_node_of_an_inactive_provider(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    """The seed opens one node per provider; the inactive one's node is not a machine."""
    from datetime import UTC, datetime

    from app.db.session import session_scope
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from sqlalchemy import select

    async with session_scope() as session:
        other = (
            await session.execute(
                select(ComputeProviderRecord).where(ComputeProviderRecord.kind == "local-docker")
            )
        ).scalar_one_or_none()
        if other is None:
            other = ComputeProviderRecord(kind="local-docker", name="local-docker")
            session.add(other)
            await session.flush()
        never = ComputeNode(provider_id=other.id, hostname=f"tohum-{uuid.uuid4().hex[:6]}")
        worked = ComputeNode(
            provider_id=other.id,
            hostname=f"eski-{uuid.uuid4().hex[:6]}",
            last_heartbeat_at=datetime.now(UTC),
        )
        session.add_all([never, worked])
        await session.flush()
        never_id, worked_id = str(never.id), str(worked.id)
    active = await _node()

    body = (await client.get("/api/v1/infrastructure", headers=researcher_headers)).json()
    shown = {node["id"] for node in body["nodes"]}
    assert str(active) in shown
    assert never_id not in shown
    # A node that worked in the past (the provider changed) stays visible with its history.
    assert worked_id in shown


async def test_overview_hides_a_demo_node_that_once_ran(
    client: Any, researcher_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The demo node is not a real machine; it is hidden once the install leaves demo mode."""
    from datetime import UTC, datetime, timedelta

    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from sqlalchemy import select

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    async with session_scope() as session:
        mock = (
            await session.execute(
                select(ComputeProviderRecord).where(ComputeProviderRecord.kind == "mock")
            )
        ).scalar_one_or_none()
        if mock is None:
            mock = ComputeProviderRecord(kind="mock", name="mock")
            session.add(mock)
            await session.flush()
        demo = ComputeNode(
            provider_id=mock.id,
            hostname=f"demo-{uuid.uuid4().hex[:6]}",
            gpu_model="Mock GPU (8 GB) - DEMO",
            last_heartbeat_at=datetime.now(UTC) - timedelta(days=8),
        )
        session.add(demo)
        await session.flush()
        demo_id = str(demo.id)
    body = (await client.get("/api/v1/infrastructure", headers=researcher_headers)).json()
    assert demo_id not in {node["id"] for node in body["nodes"]}


async def test_pulse_vram_is_the_newest_sample_across_nodes(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    older = await _node()
    newer = await _node()
    await _telemetry(older, None, [40])
    await _telemetry(newer, None, [0])
    body = (await client.get("/api/v1/dashboard/pulse", headers=researcher_headers)).json()
    assert body["vram"]["used_mb"] == 1000


async def test_polled_endpoints_share_one_host_measurement(
    client: Any, researcher_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dashboard, heartbeat, queue and hardware share one measurement (single flight + TTL)."""
    from app.services import host_metrics

    calls = {"n": 0}
    original = host_metrics._measure

    async def counted() -> host_metrics.HostMetrics:
        calls["n"] += 1
        return await original()

    host_metrics.reset_host_metrics_cache()
    monkeypatch.setattr(host_metrics, "_measure", counted)
    for path in (
        "/api/v1/infrastructure",
        "/api/v1/dashboard",
        "/api/v1/dashboard/pulse",
        "/api/v1/queue",
        "/api/v1/hardware/metrics",
        "/api/v1/hardware/detected",
    ):
        response = await client.get(path, headers=researcher_headers)
        assert response.status_code == 200, (path, response.text)
    assert calls["n"] == 1, f"host measured {calls['n']} times"
    host_metrics.reset_host_metrics_cache()


async def test_orphan_list_is_bounded(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    for _ in range(3):
        await _make_run(seeded["project_id"], status="orphaned")
    body = (
        await client.get(
            "/api/v1/infrastructure/orphans", params={"limit": 2}, headers=researcher_headers
        )
    ).json()
    assert len(body) == 2
    assert all("last_step" in item for item in body)


async def test_prometheus_refresh_is_throttled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every scrape ran disk + agent + node queries (BUG-perf-28)."""
    from app.services import telemetry_export

    calls = {"n": 0}

    async def fake_refresh() -> None:
        calls["n"] += 1

    monkeypatch.setattr(telemetry_export, "_refresh", fake_refresh)
    monkeypatch.setattr(telemetry_export, "_last_refresh", 0.0)
    for _ in range(5):
        await telemetry_export.refresh_gauges()
    assert calls["n"] == 1
    await telemetry_export.refresh_gauges(max_age=0)
    assert calls["n"] == 2


# --- Audit export (BUG-perf-25) --------------------------------------------------


async def test_audit_export_pages_by_key_and_keeps_ties(
    client: Any, admin_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Records with the same timestamp must not be lost or duplicated at a batch boundary."""
    import json

    from app.api.v1 import audit
    from app.db.session import session_scope
    from app.models.identity import AuditLog

    monkeypatch.setattr(audit, "EXPORT_BATCH", 2)
    project = uuid.uuid4()
    stamp = utcnow() - timedelta(minutes=5)
    async with session_scope() as session:
        for index in range(7):
            session.add(
                AuditLog(
                    ts=stamp if index < 5 else stamp + timedelta(seconds=index),
                    action="dataset.upload",
                    project_id=project,
                    result="success",
                    detail_json={"i": index},
                )
            )
    response = await client.get(
        "/api/v1/audit-logs/export",
        params={"project_id": str(project), "format": "jsonl"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    rows = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert sorted(row["detail"]["i"] for row in rows) == list(range(7))
    assert len({row["id"] for row in rows}) == 7
    stamps = [row["ts"] for row in rows]
    assert stamps == sorted(stamps)


# --- List endpoints (BUG-perf-2, BUG-perf-24, dataset N+1) -------------------------


async def test_dataset_list_carries_the_latest_version(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.dataset import DatasetVersion

    project_id = str(seeded["project_id"])
    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"perf-liste-{uuid.uuid4().hex[:6]}",
            "modality": "text",
            "task_type": "text-classification",
            "dataset_format": "text-classification",
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    dataset = created.json()
    async with session_scope() as session:
        session.add(
            DatasetVersion(dataset_id=uuid.UUID(dataset["id"]), version_no=2, status="ready")
        )

    page = (
        await client.get(
            "/api/v1/datasets",
            params={"project_id": project_id, "search": dataset["name"]},
            headers=researcher_headers,
        )
    ).json()
    item = next(row for row in page["items"] if row["id"] == dataset["id"])
    assert item["latest_version"]["version_no"] == 2
    assert item["latest_version"]["status"] == "ready"
    assert item["version_count"] == 2


async def test_sweep_list_accepts_limit(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    response = await client.get(
        "/api/v1/training/sweeps",
        params={"project_id": str(seeded["project_id"]), "limit": 1},
        headers=researcher_headers,
    )
    assert response.status_code == 200
    assert len(response.json()) <= 1


async def test_run_list_does_not_load_repro_payload(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A heavy JSON column not in the list response is not read; the response is still complete."""
    from app.db.session import session_scope
    from app.models.training import TrainingRun
    from sqlalchemy import update

    _job_id, run_id = await _make_run(seeded["project_id"])
    async with session_scope() as session:
        await session.execute(
            update(TrainingRun)
            .where(TrainingRun.id == run_id)
            .values(repro_json={"pad": "x" * 10_000}, final_metrics_json={"eval/f1_macro": 0.8})
        )
    page = (
        await client.get(
            "/api/v1/runs",
            params={"project_id": str(seeded["project_id"]), "limit": 200},
            headers=researcher_headers,
        )
    ).json()
    item = next(row for row in page["items"] if row["id"] == str(run_id))
    assert item["final_metrics_json"] == {"eval/f1_macro": 0.8}
    assert "repro_json" not in item
