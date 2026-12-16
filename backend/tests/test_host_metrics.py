"""Gercek donanim olcumu ve kaynak guvenilirligi testleri (istek 6).

Sorun somuttur: Docker Desktop macOS'ta konteyner, gercek makineyi degil
Linux VM'ini gorur. Bu platformda olculen 8 cekirdek / 4.8 GB, host'taki
18 cekirdek / 48 GB ile ortusmez. Bu yuzden her olcum KAYNAGINI tasir ve
konteyner icinden okunan degerler guvenilir sayilmaz.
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
    """Olcum onbellegi testler arasinda tasinmasin (ajan sahtesi her testte degisir)."""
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
    """`httpx.AsyncClient`'i sahte bir ajana baglar."""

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
    assert metrics.warnings, "Konteyner olcumu uyari tasimalidir"
    assert any("konteyner" in warning.lower() for warning in metrics.warnings)


def test_the_container_warning_points_linux_servers_to_the_host_mount() -> None:
    """Spark/Arch'ta Docker VM degildir; macOS/Windows'ta (linuxkit, WSL) VM'dir."""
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
    # Tam olarak ajanin bildirdigi degerler; yeniden olceklenmez.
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
        raise httpx.ConnectError("baglanti reddedildi", request=request)

    agent_stub(refuse)
    assert await _from_agent() is None
    # Toplama katmani yine de bir sonuc dondurur; API cokmez.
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
    """Guvenilmeyen olcumden profil TURETILMEZ; uydurma deger uretmez."""
    monkeypatch.setattr(settings, "host_agent_url", "")
    monkeypatch.setattr(settings, "host_proc_path", "/nonexistent-proc")
    assert await detected_profile() is None


def test_metrics_payload_exposes_provenance() -> None:
    payload = _from_container().to_dict()
    assert payload["source"] == "container"
    assert payload["trustworthy"] is False
    assert payload["source_description"]


# --- Onbellek (BUG-perf-1) --------------------------------------------------
#
# Yoklanan uclar (pulse, /infrastructure, /hardware/*, /queue) her istekte
# ajana gidiyordu; ajan 200 ms bekliyor, /infrastructure bunu iki kez
# yapiyordu. Olcum artik surec icinde tek ucusla paylasilir.


def _counting_agent(agent_stub, delay: float = 0.0) -> dict[str, int]:  # type: ignore[no-untyped-def]
    """Her cagriyi sayan ajan sahtesi; `usage_percent` cagri sirasini tasir."""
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
    assert calls["n"] == 1, "10 esanli istek tek olcumu paylasmali"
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
    """Bayat (TTL'i gecmis ama izinli) olcum BEKLEMEDEN doner; tazeleme arkada yapilir.

    Arayuz 10-20 sn'de bir yoklar; yalnizca 4 sn'lik TTL tek kullanicida
    hic ise yaramazdi (her yoklama yine ajani beklerdi).
    """
    from app.services import host_metrics as module

    calls = _counting_agent(agent_stub, delay=0.05)
    await collect_host_metrics()
    assert calls["n"] == 1
    # Olcumu 10 sn eskit: TTL (4 sn) gecti, izinli bayatlik (60 sn) gecmedi.
    monkeypatch.setattr(module._cache, "measured_at", module._cache.measured_at - 10)

    stale = await asyncio.wait_for(collect_host_metrics(), timeout=0.04)
    assert stale.cpu_usage_percent == 1, "bayat deger beklemeden donmeli"
    await asyncio.sleep(0.1)
    assert calls["n"] == 2, "arka planda TEK tazeleme yapilmali"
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
    """Once/sonra karsilastirmasi (temizlik) onbellege guvenmemeli."""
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
    assert second.disks, "onbellekteki olcum cagiranin degisikliginden etkilenmemeli"


async def test_payload_carries_measurement_time(agent_stub) -> None:  # type: ignore[no-untyped-def]
    _counting_agent(agent_stub)
    payload = (await collect_host_metrics()).to_dict()
    assert payload["measured_at"]


async def test_disk_status_reuses_the_callers_measurement(agent_stub) -> None:  # type: ignore[no-untyped-def]
    """/infrastructure ayni istekte ajani iki kez cagiriyordu."""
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
    assert calls["n"] == 1, "disk durumu verilen olcumu kullanmali"
    assert any(m["role"] == "host" for m in status.measurements)


# --- ajan yokken GPU worker'inin olcumu ------------------------------------------


@pytest.mark.integration
async def test_without_an_agent_the_gpu_workers_measurement_is_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Arch (RTX 4060): ajan yokken Donanim sayfasi "Olculemeyen donanim
    (varsayim: 8 GB)" diyordu; GPU worker'i karti NVML ile olcmustu."""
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
        # Mock saglayicinin dugumu uydurmadir; olcum sayilmaz.
        monkeypatch.setattr(settings, "compute_provider", "mock")
        assert await detected_profile() is None
    finally:
        async with session_scope() as session:
            node = (
                await session.execute(select(ComputeNode).where(ComputeNode.hostname == hostname))
            ).scalar_one()
            await session.delete(node)
