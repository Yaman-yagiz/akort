"""Disk koruyucusu DOGRU diski izlemeli.

Bulunan gercek hata: host ajani macOS dosya sistemini olcuyordu
(`/Users/...`, 995 GB, %51) ve olcum "guvenilir" isaretliydi. Ama
PostgreSQL, MinIO ve checkpoint'ler Docker VM'inin 63 GB'lik sanal
diskinde yasiyor. Test sirasinda o disk doldu:

  postgres  FATAL: could not write lock file "postmaster.pid":
            No space left on device
  redis     MISCONF ... unable to persist to disk
  worker    oldu, API 500 vermeye basladi

Platform bu sure boyunca diskin %51 dolu ve esigin ALTINDA oldugunu
raporluyordu. Guvenilir bir olcum, YANLIS DISKIN olcumu oldugunda ise
yaramaz.
"""

from __future__ import annotations

import inspect

from app.services.disk import DiskStatus


def _status(**kw) -> DiskStatus:
    base = {
        "total_bytes": 100,
        "used_bytes": 50,
        "free_bytes": 50,
        "used_percent": 50.0,
        "threshold_percent": 85,
        "checkpoint_bytes": 0,
        "artifact_bytes": 0,
    }
    base.update(kw)
    return DiskStatus(**base)


def test_the_guard_reports_every_disk_it_looked_at() -> None:
    """Tek bir sayi gostermek yaniltiyordu; hepsi yanit icinde."""
    status = _status(
        measurements=[
            {"role": "veri", "source": "container", "path": "/data", "used_percent": 98.0},
            {"role": "host", "source": "host-agent", "path": "/Users/x", "used_percent": 51.0},
        ]
    )
    payload = status.to_dict()
    assert len(payload["measurements"]) == 2
    assert {m["role"] for m in payload["measurements"]} == {"veri", "host"}


def test_the_decision_uses_the_tightest_disk_not_the_friendliest() -> None:
    """Koruyucunun isi HERHANGI bir ilgili disk dolmadan durdurmaktir."""
    source = inspect.getsource(__import__("app.services.disk", fromlist=["disk"]).disk_status)
    assert "max(measurements" in source
    assert "used_percent" in source


def test_a_full_data_disk_trips_the_threshold_even_when_the_host_is_empty() -> None:
    status = _status(used_percent=98.0, source="container", path="/data")
    assert status.over_threshold is True


def test_an_empty_disk_does_not_trip_it() -> None:
    assert _status(used_percent=50.0).over_threshold is False


def test_the_data_disk_is_always_measured() -> None:
    """Host ajani olsa DA verinin yazildigi yer olculmeli.

    Eski kod host ajani varsa konteyner olcumune HIC bakmiyordu
    (`if primary is not None: ... else: shutil.disk_usage(...)`).
    """
    from app.services import disk

    source = inspect.getsource(disk._collect_measurements)
    data_index = source.index("shutil.disk_usage")
    host_index = source.index("collect_host_metrics(")
    assert data_index < host_index, "veri diski host ajanindan ONCE ve kosulsuz olculmeli"
    assert "else" not in source[data_index - 200 : data_index]


def test_trustworthy_still_describes_the_measurement_source() -> None:
    assert _status(source="host-agent").to_dict()["trustworthy"] is True
    assert _status(source="container").to_dict()["trustworthy"] is False
