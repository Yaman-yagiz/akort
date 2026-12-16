"""Disk kullanimi ve checkpoint alani (Bolum 2.4).

Global disk esigi asilirsa yeni job kuyruga ALINMAZ. Infrastructure
ekraninda toplam disk ile checkpoint'lerin kapladigi alan AYRI gosterilir.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.metrics import checkpoint_bytes, disk_usage_percent
from app.models.outputs import Artifact, Checkpoint
from app.services import disk_release
from app.services.disk_release import RELEASE_WINDOW_SECONDS
from app.services.host_metrics import HOST_METRICS_TTL_SECONDS, HostMetrics


@dataclass(slots=True)
class DiskStatus:
    total_bytes: int
    used_bytes: int
    free_bytes: int
    used_percent: float
    threshold_percent: int
    checkpoint_bytes: int
    artifact_bytes: int
    source: str = "container"
    """Karari VEREN olcumun kaynagi: host-agent | host-mount | container."""

    path: str | None = None

    measurements: list[dict[str, Any]] = field(default_factory=list)
    """Bakilan TUM diskler. Karar bunlarin en DOLU olanina gore verilir."""

    recently_deleted_bytes: int = 0
    """Son pencerede silinen ve nesne deposunun henuz iade etmemis olabilecegi alan."""

    @property
    def over_threshold(self) -> bool:
        return self.used_percent >= self.threshold_percent

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_bytes": self.total_bytes,
            "used_bytes": self.used_bytes,
            "free_bytes": self.free_bytes,
            "reserved_bytes": max(0, self.total_bytes - self.used_bytes - self.free_bytes),
            "used_percent": round(self.used_percent, 2),
            "percent_definition": "used / (used + free) (df ile ayni; root rezervi haric)",
            "threshold_percent": self.threshold_percent,
            "over_threshold": self.over_threshold,
            "checkpoint_bytes": self.checkpoint_bytes,
            "artifact_bytes": self.artifact_bytes,
            "source": self.source,
            "path": self.path,
            "trustworthy": self.source in {"host-agent", "host-mount"},
            # Yalnizca karar veren olcumu gostermek yaniltiyordu: host
            # diski %51'de gorunurken verinin yasadigi disk %98'deydi.
            # Bakilan her disk yaninda tasinir.
            "measurements": self.measurements,
            # Silme sonrasi alan birkac dakika gecikmeyle iade edilir (disk_release).
            "recently_deleted_bytes": self.recently_deleted_bytes,
            "release_window_minutes": RELEASE_WINDOW_SECONDS // 60,
        }

    def release_hint(self) -> str:
        """Esik asildiginda mesaja eklenecek not; yakinda silme yoksa bos."""
        if self.recently_deleted_bytes <= 0:
            return ""
        gib = self.recently_deleted_bytes / 1024**3
        return (
            f" Son {RELEASE_WINDOW_SECONDS // 60} dakikada {gib:.2f} GiB silindi; nesne deposu "
            "bu alani birkac dakika icinde iade eder, biraz sonra tekrar deneyin."
        )


def used_percent(used_bytes: int, free_bytes: int, total_bytes: int) -> float:
    """Doluluk yuzdesi, `df` ve psutil `percent` ile AYNI tanim.

    `used / (used + free)`: ext4 varsayilan olarak diskin %5'ini root'a
    ayirir ve bu rezerv ne "used" ne "free"dir. Eskiden `used / total`
    kullaniliyordu; ayni anda API %80.9 derken konteynerdeki `df` %86
    diyordu. Postgres ve MinIO root DEGILDIR, rezervi kullanamaz: disk
    onlar icin `df`'in soyledigi anda dolar. %85 esigi bu yuzden fiilen
    ~%89.5'te devreye giriyordu. Rezerv yoksa (APFS, total = used + free)
    iki tanim aynidir.
    """
    usable = used_bytes + free_bytes
    if usable <= 0:
        return 0.0 if total_bytes <= 0 else 100.0
    return used_bytes / usable * 100


def _measurement(
    *, source: str, path: Any, total: int, used: int, free: int, role: str
) -> dict[str, Any]:
    return {
        "source": source,
        "path": path,
        "total_bytes": total,
        "used_bytes": used,
        "free_bytes": free,
        # Kok kullaniciya ayrilmis, uygulamalarin kullanamayacagi alan.
        "reserved_bytes": max(0, total - used - free),
        "used_percent": round(used_percent(used, free, total), 2),
        "percent_definition": "used / (used + free) (df ile ayni; root rezervi haric)",
        "role": role,
    }


async def _collect_measurements(
    *, host: HostMetrics | None = None, max_age: float = HOST_METRICS_TTL_SECONDS
) -> list[dict[str, Any]]:
    """Bakilmasi gereken TUM diskler.

    Neden birden fazla: host ajani macOS dosya sistemini olcer
    (`/Users/...`, 995 GB) ama PostgreSQL, MinIO ve checkpoint'ler Docker
    VM'inin sanal diskinde yasar (63 GB). Testte o disk doldu; postgres
    `No space left on device` ile yeniden baslatma dongusune girdi, Redis
    yazma yapamaz hale geldi, worker oldu - ve platform bu sure boyunca
    diskin %51 dolu ve esigin ALTINDA oldugunu raporluyordu.

    Guvenilir bir olcum, YANLIS DISKIN olcumu oldugunda ise yaramaz.

    `host`: ayni istekte zaten alinmis host olcumu (ajan ikinci kez
    cagrilmaz). `max_age`: host olcumunun kabul edilen yasi (sn).
    """
    from app.services.host_metrics import collect_host_metrics

    found: list[dict[str, Any]] = []

    # 1) Verinin gercekten yazildigi yer (konteyner icinden gorulen).
    for candidate in (settings.checkpoint_root_path, "/"):
        try:
            usage = shutil.disk_usage(candidate)
        except OSError:
            continue
        found.append(
            _measurement(
                source="container",
                path=candidate,
                total=int(usage.total),
                used=int(usage.used),
                free=int(usage.free),
                role="veri" if candidate == settings.checkpoint_root_path else "kok",
            )
        )
        break

    # 2) Host ajaninin gordugu disk (varsa). Bilgilendiricidir ama tek
    #    basina karar VERDIRMEZ.
    metrics = host if host is not None else await collect_host_metrics(max_age=max_age)
    primary = metrics.primary_disk()
    if primary is not None and int(primary.get("total_bytes") or 0) > 0:
        found.append(
            _measurement(
                source=str(metrics.source),
                path=primary.get("path"),
                total=int(primary["total_bytes"]),
                used=int(primary["used_bytes"]),
                free=int(primary["free_bytes"]),
                role="host",
            )
        )

    if not found:
        found.append(
            _measurement(source="container", path="/", total=0, used=0, free=0, role="bilinmiyor")
        )
    return found


async def disk_status(
    session: AsyncSession,
    *,
    host: HostMetrics | None = None,
    max_age: float = HOST_METRICS_TTL_SECONDS,
) -> DiskStatus:
    """Disk durumu; olcum EN GUVENILIR kaynaktan alinir (Bolum 15.2).

    Konteyner icinden okunan deger macOS/Windows'ta Docker VM'ine aittir;
    host ajani veya host mount varsa gercek makine degerleri kullanilir.

    Host olcumu birkac saniye onbellekte tutulur (yoklanan ekranlar);
    once/sonra karsilastirmasi yapan cagiran `max_age=0` vermelidir.
    """
    measurements = await _collect_measurements(host=host, max_age=max_age)
    # Koruyucunun isi, HERHANGI bir ilgili disk dolmadan durdurmaktir;
    # bu yuzden en IYIMSER degil en DAR olcum esas alinir.
    decisive = max(measurements, key=lambda m: m["used_percent"])
    total = int(decisive["total_bytes"])
    used = int(decisive["used_bytes"])
    free = int(decisive["free_bytes"])
    source = str(decisive["source"])
    path = decisive.get("path")

    ckpt_total = int(
        (
            await session.execute(
                select(func.coalesce(func.sum(Checkpoint.size_bytes), 0)).where(
                    Checkpoint.deleted_at.is_(None)
                )
            )
        ).scalar_one()
    )
    artifact_total = int(
        (
            await session.execute(select(func.coalesce(func.sum(Artifact.size_bytes), 0)))
        ).scalar_one()
    )

    percent = float(decisive["used_percent"])
    disk_usage_percent.set(percent)
    checkpoint_bytes.set(ckpt_total)

    return DiskStatus(
        total_bytes=total,
        used_bytes=used,
        free_bytes=free,
        used_percent=percent,
        threshold_percent=settings.disk_usage_threshold_percent,
        checkpoint_bytes=ckpt_total,
        artifact_bytes=artifact_total,
        source=source,
        path=path,
        measurements=measurements,
        recently_deleted_bytes=await disk_release.pending_bytes(),
    )
