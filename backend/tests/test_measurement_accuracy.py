"""Olcumlerin DOGRULUGU: disk, enerji, GPU-saat, tepe bellek etiketi, birim.

BUG-perf-17: disk yuzdesi ext4 rezervini yok sayiyordu (API %80.9, df %86).
BUG-perf-18: pano ve kota ayni "GPU-saat" adiyla farkli sayilar; "GB" aslinda GiB.
BUG-perf-19: enerji kapsamasi 1'i asabiliyordu; suren kosu "olculdu" diyordu.
BUG-perf-29: MPS'te "tepe VRAM" surec RSS'i; etiketlenmiyordu.
"""

from __future__ import annotations

import uuid
from collections import namedtuple
from datetime import timedelta
from typing import Any

import pytest
from app.services import disk, quotas, resources

from .conftest import requires_docker

GIB = 1024**3


# --- Disk ------------------------------------------------------------------


def test_used_percent_matches_df_not_used_over_total() -> None:
    """Canli olcum: 53.29 GB kullanilan, 9.21 GB bos, 3.37 GB root rezervi.

    `df` %86 diyordu; eski hesap (used / total) %80.9.
    """
    used, free, reserved = int(53.29 * GIB), int(9.21 * GIB), int(3.37 * GIB)
    total = used + free + reserved
    assert disk.used_percent(used, free, total) == pytest.approx(85.27, abs=0.01)
    assert used / total * 100 == pytest.approx(80.9, abs=0.1)
    # Rezervsiz dosya sisteminde (APFS) iki tanim aynidir.
    assert disk.used_percent(60, 40, 100) == 60.0


@requires_docker
async def test_disk_status_decides_with_the_df_percentage(
    session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = namedtuple("usage", "total used free")
    used, free, reserved = int(53.29 * GIB), int(9.21 * GIB), int(3.37 * GIB)
    monkeypatch.setattr(
        disk.shutil, "disk_usage", lambda _path: usage(used + free + reserved, used, free)
    )

    class _NoHost:
        def primary_disk(self) -> None:
            return None

    async def _no_host(**_kwargs: Any) -> _NoHost:
        return _NoHost()

    monkeypatch.setattr("app.services.host_metrics.collect_host_metrics", _no_host)
    monkeypatch.setattr(disk.settings, "disk_usage_threshold_percent", 85)
    status = await disk.disk_status(session)
    assert status.used_percent == pytest.approx(85.27, abs=0.01)
    # Eski hesapla %80.9 esigin ALTINDA kalirdi; df'e gore disk esigin ustunde.
    assert status.over_threshold is True
    payload = status.to_dict()
    assert payload["reserved_bytes"] == reserved
    assert "df" in payload["percent_definition"]


# --- Enerji ------------------------------------------------------------------


def _samples(start: float, count: int, *, step: float = 5.0, watts: float = 100.0):
    return [{"ts": start + i * step, "power_watts": watts} for i in range(count)]


def test_a_running_run_is_not_reported_as_measured() -> None:
    """Sure yokken (kosu suruyor) kapsama kontrolu atlaniyor ve measured=True donuyordu."""
    block = resources.energy_summary(_samples(0.0, 20), duration_seconds=None)
    assert block["measured"] is False
    assert block["reason"] == "run_in_progress"
    assert block["kwh"] is None


def test_telemetry_is_clipped_to_the_run_window() -> None:
    """600 sn telemetri, 300 sn kosu: eskiden kapsama 1.98 ve enerji iki kati."""
    samples = _samples(-150.0, 121)  # -150 .. +450 sn, 100 W
    block = resources.energy_summary(samples, duration_seconds=300, window_start=0.0)
    assert block["measured"] is True
    assert block["coverage_ratio"] == 1.0
    assert block["wh"] == pytest.approx(300 * 100 / 3600, abs=1e-3)


def test_overrunning_telemetry_without_a_window_is_not_claimed() -> None:
    block = resources.energy_summary(_samples(0.0, 121), duration_seconds=300)
    assert block["measured"] is False
    assert block["reason"] == "telemetry_exceeds_run"
    assert block["coverage_ratio"] is None


def test_window_clipping_interpolates_at_the_edges() -> None:
    samples = [{"ts": 0.0, "power_watts": 0.0}, {"ts": 10.0, "power_watts": 100.0}]
    result = resources.integrate_power(samples, window=(5.0, 10.0))
    # 5..10 sn arasi 50 W -> 100 W: ortalama 75 W x 5 sn.
    assert result["covered_seconds"] == 5.0
    assert result["wh"] == pytest.approx(75 * 5 / 3600, abs=1e-4)


# --- Tepe bellek etiketi -----------------------------------------------------


def test_peak_memory_on_mps_is_labelled_as_process_rss() -> None:
    label = resources.peak_memory_label(2973, "mps")
    assert label is not None and label["kind"] == "process_rss"
    assert "VRAM olcumu DEGILDIR" in label["label"]
    assert resources.peak_memory_label(2973, "cuda")["kind"] == "gpu_memory"  # type: ignore[index]
    assert resources.peak_memory_label(None, "mps") is None
    summary = resources.summarize(
        duration_seconds=60,
        throughput={},
        final_metrics={},
        peak_vram_mb=2973,
        accelerator_backend="mps",
    )
    assert summary["peak_memory"]["kind"] == "process_rss"


# --- GPU-saat: tek tanim -----------------------------------------------------


async def _project_with_runs() -> tuple[uuid.UUID, dict[str, float], Any]:
    """Yeni bir projede farkli durumlarda kosular; `now` anindaki beklenen GPU-saniyeleri.

    Suren kosu sorgu anina kadar sayilir: `now`dan sonra gecen sure kadar fazlasi.
    """
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.identity import Project
    from app.models.training import TrainingJob, TrainingRun
    from sqlalchemy import select

    now = utcnow()
    async with session_scope() as session:
        org_id = (await session.execute(select(Project.org_id).limit(1))).scalar_one()
        project = Project(
            org_id=org_id,
            name=f"gpu-saat-{uuid.uuid4().hex[:6]}",
            slug=f"gpu-saat-{uuid.uuid4().hex[:6]}",
        )
        session.add(project)
        await session.flush()
        cases = {
            "completed": (100, "completed", False, None),
            "mock": (50, "completed", True, None),
            "orphaned": (None, "failed", False, 30),
            "orphaned_no_heartbeat": (None, "failed", False, None),
            "running": (None, "running", False, None),
        }
        for name, (duration, status, is_mock, heartbeat) in cases.items():
            job = TrainingJob(
                project_id=project.id,
                name=f"gpu-{name}",
                template_key="text-classification",
                template_version="1",
                config_json={},
                status=status,
                stage="done",
                provider_kind="local-docker",
                is_mock=is_mock,
            )
            session.add(job)
            await session.flush()
            session.add(
                TrainingRun(
                    job_id=job.id,
                    project_id=project.id,
                    seed=42,
                    is_mock=is_mock,
                    duration_seconds=duration,
                    created_at=now - timedelta(seconds=40),
                    last_heartbeat_at=(
                        now - timedelta(seconds=40) + timedelta(seconds=heartbeat)
                        if heartbeat is not None
                        else None
                    ),
                )
            )
        await session.flush()
        return (
            project.id,
            {
                "completed": 100,
                "mock": 0,
                "orphaned": 30,
                "orphaned_no_heartbeat": 0,
                "running": 40,
            },
            now,
        )


@requires_docker
async def test_quota_and_dashboard_use_the_same_gpu_hours(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope

    project_id, expected, now = await _project_with_runs()
    total_seconds = sum(expected.values())
    async with session_scope() as session:
        used = await quotas.usage(session, project_id)
    # Suren kosu: alt sinir `now`daki toplam, ust sinir o ana kadar gecen sure
    # kadar fazlasi (+ `gpu_hours`'un 4 ondalik yuvarlamasi, 0,36 sn).
    drift = (utcnow() - now).total_seconds()
    assert total_seconds - 0.36 <= used["gpu_hours"] * 3600 <= total_seconds + drift + 0.36
    assert used["storage_unit"] == "GiB"
    assert used["gpu_hours_definition"] == resources.GPU_HOURS_DEFINITION

    response = await client.get(
        "/api/v1/dashboard", params={"project_id": str(project_id)}, headers=admin_headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    drift = (utcnow() - now).total_seconds()
    assert total_seconds <= body["total_gpu_seconds"] <= total_seconds + drift + 0.01
    assert body["gpu_hours_definition"] == resources.GPU_HOURS_DEFINITION
