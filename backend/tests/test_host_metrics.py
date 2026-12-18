"""Tests for real hardware measurement and source reliability (request 6).

The problem is concrete: with Docker Desktop on macOS the container sees the
Linux VM, not the real machine. The 8 cores / 4.8 GB measured on this platform
do not match the host's 18 cores / 48 GB. So every measurement carries its SOURCE
and values read from inside a container are not considered reliable.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
from app.core.config import settings
from app.services.host_metrics import (
    SOURCE_TRUST,
    HostMetrics,
    MetricsSource,
    _from_agent,
    _from_container,
    collect_host_metrics,
    detected_profile,
    reset_host_metrics_cache,
)


@pytest.fixture(autouse=True)
def _fresh_cache():  # type: ignore[no-untyped-def]
    """Keep the measurement cache from leaking between tests (the agent stub changes per test)."""
    reset_host_metrics_cache()
    yield
    reset_host_metrics_cache()


AGENT_PAYLOAD = {
    "agent_version": "1",
    "host": {"hostname": "arch-kutu", "platform": "Linux-6.11", "machine": "x86_64"},
    "cpu": {
        "logical_cores": 18,
        "physical_cores": 12,
        "usage_percent": 7.5,
        "model": "AMD Ryzen 9 7900X",
        "load_average": [0.5, 0.4, 0.3],
    },
    "memory": {"total_mb": 49_152, "used_mb": 12_000, "used_percent": 24.4, "swap_used_mb": 0},
    "disks": [{"path": "/", "total_bytes": 994_000_000_000, "used_bytes": 400_000_000_000}],
    "gpus": [{"name": "NVIDIA GeForce RTX 4060", "memory_total_mb": 8188}],
    "memory_bandwidth": {"measured_gbps": 125.5, "method": "stream-copy"},
    "suggested_profile": {
        "backend": "cuda",
        "name": "NVIDIA GeForce RTX 4060",
        "accelerator_memory_mb": 8188,
        "unified_memory": False,
    },
}


class _StubTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler) -> None:  # type: ignore[no-untyped-def]
        self.handler = handler
        self.seen: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        return self.handler(request)


@pytest.fixture
def agent_stub(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """Wires `httpx.AsyncClient` to a fake agent."""

    def install(
        handler, *, url: str = "http://host.docker.internal:9109", token: str | None = None
    ):  # type: ignore[no-untyped-def]
        transport = _StubTransport(handler)
        original = httpx.AsyncClient

        def factory(*args, **kwargs):  # type: ignore[no-untyped-def]
            kwargs["transport"] = transport
            return original(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", factory)
        monkeypatch.setattr(settings, "host_agent_url", url)
        if token is not None:
            from pydantic import SecretStr

            monkeypatch.setattr(settings, "host_agent_token", SecretStr(token))
        return transport

    return install


def test_source_trust_covers_every_source() -> None:
    assert set(SOURCE_TRUST) == set(MetricsSource)


def test_container_source_is_never_trusted() -> None:
    assert HostMetrics(source=MetricsSource.CONTAINER).is_trustworthy is False
    assert HostMetrics(source=MetricsSource.UNKNOWN).is_trustworthy is False
    assert HostMetrics(source=MetricsSource.HOST_AGENT).is_trustworthy is True
    assert HostMetrics(source=MetricsSource.HOST_MOUNT).is_trustworthy is True


def test_container_reading_warns_that_values_may_be_wrong() -> None:
    metrics = _from_container()
    assert metrics.source == MetricsSource.CONTAINER
    assert metrics.warnings, "A container measurement must carry a warning"
    assert any("container" in warning.lower() for warning in metrics.warnings)


def test_the_container_warning_points_linux_servers_to_the_host_mount() -> None:
    """On Spark/Arch Docker is not a VM; on macOS/Windows (linuxkit, WSL) it is a VM."""
    from app.services.host_metrics import container_warning

    assert "AKORT_HOST_METRICS=1" in container_warning("Linux", "7.0.0-1019-nvidia")
    for release in ("6.10.14-linuxkit", "5.15.153.1-microsoft-standard-WSL2"):
        warning = container_warning("Linux", release)
        assert "AKORT_HOST_METRICS" not in warning
        assert "make agent" in warning


async def test_agent_values_are_used_verbatim(agent_stub) -> None:  # type: ignore[no-untyped-def]
    agent_stub(lambda request: httpx.Response(200, json=AGENT_PAYLOAD))
    metrics = await _from_agent()
    assert metrics is not None
    assert metrics.source == MetricsSource.HOST_AGENT
    assert metrics.is_trustworthy
    # Exactly the values the agent reported; not rescaled.
    assert metrics.cpu_logical == 18
    assert metrics.ram_total_mb == 49_152
    assert metrics.memory_bandwidth_gbps == 125.5
    assert metrics.gpus[0]["memory_total_mb"] == 8188
    assert metrics.disks[0]["total_bytes"] == 994_000_000_000


async def test_agent_request_carries_the_bearer_token(agent_stub) -> None:  # type: ignore[no-untyped-def]
    transport = agent_stub(
        lambda request: httpx.Response(200, json=AGENT_PAYLOAD), token="gizli-anahtar"
    )
    await _from_agent()
    assert transport.seen
    assert transport.seen[0].headers["Authorization"] == "Bearer gizli-anahtar"
    assert transport.seen[0].url.path == "/metrics"


async def test_unreachable_agent_falls_back_without_raising(agent_stub) -> None:  # type: ignore[no-untyped-def]
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    agent_stub(refuse)
    assert await _from_agent() is None
    # The aggregation layer still returns a result; the API does not crash.
    metrics = await collect_host_metrics()
    assert metrics.source in set(MetricsSource)


async def test_agent_error_status_is_not_treated_as_data(agent_stub) -> None:  # type: ignore[no-untyped-def]
    agent_stub(lambda request: httpx.Response(401, json={"error": "unauthorized"}))
    assert await _from_agent() is None


async def test_detected_profile_prefers_the_agent_suggestion(agent_stub) -> None:  # type: ignore[no-untyped-def]
    agent_stub(lambda request: httpx.Response(200, json=AGENT_PAYLOAD))
    profile = await detected_profile()
    assert profile is not None
    assert profile["backend"] == "cuda"
    assert profile["accelerator_memory_mb"] == 8188
    assert profile["cpu_cores"] == 18
    assert profile["source"] == "host-agent"


async def test_detected_profile_is_none_without_a_trustworthy_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No profile is DERIVED from an unreliable measurement; no made-up values."""
    monkeypatch.setattr(settings, "host_agent_url", "")
    monkeypatch.setattr(settings, "host_proc_path", "/nonexistent-proc")
    assert await detected_profile() is None


def test_metrics_payload_exposes_provenance() -> None:
    payload = _from_container().to_dict()
    assert payload["source"] == "container"
    assert payload["trustworthy"] is False
    assert payload["source_description"]


# --- Cache (BUG-perf-1) -----------------------------------------------------
#
# The polled endpoints (pulse, /infrastructure, /hardware/*, /queue) went to the
# agent on every request; the agent waits 200 ms, and /infrastructure did this
# twice. A measurement is now shared in-process as a single flight.


def _counting_agent(agent_stub, delay: float = 0.0) -> dict[str, int]:  # type: ignore[no-untyped-def]
    """Agent stub that counts every call; `usage_percent` carries the call order."""
    calls = {"n": 0}

    async def handle(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if delay:
            await asyncio.sleep(delay)
        cpu = {**AGENT_PAYLOAD["cpu"], "usage_percent": calls["n"]}  # type: ignore[dict-item]
        disks = [{"path": "/", "total_bytes": 1000, "used_bytes": 400, "free_bytes": 600}]
        return httpx.Response(200, json={**AGENT_PAYLOAD, "cpu": cpu, "disks": disks})

    transport = agent_stub(lambda request: httpx.Response(200, json=AGENT_PAYLOAD))
    transport.handle_async_request = handle
    return calls


async def test_concurrent_requests_share_one_agent_call(agent_stub) -> None:  # type: ignore[no-untyped-def]
    calls = _counting_agent(agent_stub, delay=0.05)
    results = await asyncio.gather(*(collect_host_metrics() for _ in range(10)))
    assert calls["n"] == 1, "10 concurrent requests must share one measurement"
    assert {r.cpu_usage_percent for r in results} == {1}


async def test_fresh_measurement_is_reused_within_ttl(agent_stub) -> None:  # type: ignore[no-untyped-def]
    calls = _counting_agent(agent_stub)
    first = await collect_host_metrics()
    second = await collect_host_metrics()
    assert calls["n"] == 1
    assert first.measured_at is not None
    assert second.measured_at == first.measured_at


async def test_stale_measurement_is_served_and_refreshed_in_background(
    agent_stub,  # type: ignore[no-untyped-def]
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale (past TTL but allowed) measurement returns WITHOUT WAITING; refresh runs behind.

    The UI polls every 10-20 s; a 4 s TTL alone would be useless for a single
    user (every poll would still wait for the agent).
    """
    from app.services import host_metrics as module

    calls = _counting_agent(agent_stub, delay=0.05)
    await collect_host_metrics()
    assert calls["n"] == 1
    # Age the measurement by 10 s: past the TTL (4 s), within the allowed staleness (60 s).
    monkeypatch.setattr(module._cache, "measured_at", module._cache.measured_at - 10)

    stale = await asyncio.wait_for(collect_host_metrics(), timeout=0.04)
    assert stale.cpu_usage_percent == 1, "the stale value must be returned without waiting"
    await asyncio.sleep(0.1)
    assert calls["n"] == 2, "exactly ONE refresh must run in the background"
    fresh = await collect_host_metrics()
    assert fresh.cpu_usage_percent == 2


async def test_too_old_measurement_is_awaited(agent_stub, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    from app.services import host_metrics as module

    calls = _counting_agent(agent_stub)
    await collect_host_metrics()
    monkeypatch.setattr(module._cache, "measured_at", module._cache.measured_at - 3600)
    current = await collect_host_metrics()
    assert calls["n"] == 2
    assert current.cpu_usage_percent == 2


async def test_max_age_zero_always_measures(agent_stub) -> None:  # type: ignore[no-untyped-def]
    """A before/after comparison (cleanup) must not rely on the cache."""
    calls = _counting_agent(agent_stub)
    await collect_host_metrics(max_age=0)
    await collect_host_metrics(max_age=0)
    assert calls["n"] == 2


async def test_callers_get_a_private_copy(agent_stub) -> None:  # type: ignore[no-untyped-def]
    _counting_agent(agent_stub)
    first = await collect_host_metrics()
    first.warnings.append("cagiranin eklemesi")
    first.disks.clear()
    second = await collect_host_metrics()
    assert "cagiranin eklemesi" not in second.warnings
    assert second.disks, "the cached measurement must not be affected by the caller's change"


async def test_payload_carries_measurement_time(agent_stub) -> None:  # type: ignore[no-untyped-def]
    _counting_agent(agent_stub)
    payload = (await collect_host_metrics()).to_dict()
    assert payload["measured_at"]


async def test_disk_status_reuses_the_callers_measurement(agent_stub) -> None:  # type: ignore[no-untyped-def]
    """/infrastructure called the agent twice in the same request."""
    from app.services import disk

    calls = _counting_agent(agent_stub)
    host = await collect_host_metrics(max_age=0)
    assert calls["n"] == 1

    class _Result:
        def scalar_one(self) -> int:
            return 0

    class _Session:
        async def execute(self, _stmt: object) -> _Result:
            return _Result()

    status = await disk.disk_status(_Session(), host=host, max_age=0)  # type: ignore[arg-type]
    assert calls["n"] == 1, "the disk status must use the given measurement"
    assert any(m["role"] == "host" for m in status.measurements)


# --- GPU worker measurement without an agent ---------------------------------------


@pytest.mark.integration
async def test_without_an_agent_the_gpu_workers_measurement_is_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Arch (RTX 4060): without an agent the Hardware page said "Olculemeyen donanim
    (varsayim: 8 GB)"; the GPU worker had measured the card with NVML."""
    import uuid
    from datetime import UTC, datetime

    from app.db.session import session_scope
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from app.services.hardware import active_accelerator_name
    from sqlalchemy import select

    monkeypatch.setattr(settings, "host_agent_url", "")
    monkeypatch.setattr(settings, "host_proc_path", "/nonexistent-proc")
    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    hostname = f"test-worker-{uuid.uuid4().hex[:6]}"
    async with session_scope() as session:
        provider = (
            await session.execute(
                select(ComputeProviderRecord).where(ComputeProviderRecord.kind == "local-docker")
            )
        ).scalar_one_or_none()
        if provider is None:
            provider = ComputeProviderRecord(kind="local-docker", name="Yerel Docker")
            session.add(provider)
            await session.flush()
        session.add(
            ComputeNode(
                provider_id=provider.id,
                hostname=hostname,
                gpu_model="NVIDIA GeForce RTX 4060",
                gpu_count=1,
                vram_total_mb=8188,
                cpu_cores=8,
                ram_total_mb=15796,
                backend="cuda",
                status="online",
                last_heartbeat_at=datetime.now(UTC),
                meta_json={"memory_source": "nvml", "compute_capability": "8.9"},
            )
        )
    try:
        profile = await detected_profile()
        assert profile is not None
        assert (profile["name"], profile["accelerator_memory_mb"]) == (
            "NVIDIA GeForce RTX 4060",
            8188,
        )
        assert profile["source"] == "worker"
        assert profile["compute_capability"] == "8.9"
        assert await active_accelerator_name() == "NVIDIA GeForce RTX 4060"
        # The mock provider's node is made up; it does not count as a measurement.
        monkeypatch.setattr(settings, "compute_provider", "mock")
        assert await detected_profile() is None
    finally:
        async with session_scope() as session:
            node = (
                await session.execute(select(ComputeNode).where(ComputeNode.hostname == hostname))
            ).scalar_one()
            await session.delete(node)
