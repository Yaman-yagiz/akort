"""Job durum makinesi (Bolum 4.2).

Gecerli gecisler acikca tanimlidir; gecersiz gecis hata firlatir.

    queued -> preparing -> running -> completed
                        \\-> failed / cancelled
    queued -> failed (validation)
    cancelled / orphaned -> (yeni is)       (checkpoint'ten devam; duraklatma budur)
    running -> failed(oom) -> queued        (otomatik downscale retry, 1 kez)
    * -> orphaned                           (heartbeat bayat)
    orphaned -> preparing / running         (kosturucu isi geri alir)
"""

from __future__ import annotations

from app.core.errors import InvalidStateTransition
from app.models.enums import JobStatus

ALLOWED_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset(
        {JobStatus.PREPARING, JobStatus.CANCELLED, JobStatus.FAILED, JobStatus.ORPHANED}
    ),
    JobStatus.PREPARING: frozenset(
        {JobStatus.RUNNING, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.ORPHANED}
    ),
    JobStatus.RUNNING: frozenset(
        {
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
            JobStatus.ORPHANED,
        }
    ),
    # OOM sonrasi otomatik downscale retry icin failed -> queued izinlidir.
    JobStatus.FAILED: frozenset({JobStatus.QUEUED}),
    # Orphan job kullanici onayiyla checkpoint'ten devam ettirilebilir.
    #
    # PREPARING/RUNNING da izinlidir: supurucunun karari bir TAHMINDIR
    # (kalp atisi bayat), kosturucunun varligi ise DOGRUDAN KANITTIR
    # (is su anda bu worker'da, bu konteynerle yurutuluyor). Kanit
    # tahmini yener.
    #
    # Bu izin olmadan kosturucu `InvalidStateTransition` ile oluyor ve
    # konteyner SAHIPSIZ kosmaya devam ediyordu: hicbir sey onu
    # sonlandirmiyor, GPU rezervasyonunu hicbir sey birakmiyordu.
    JobStatus.ORPHANED: frozenset(
        {
            JobStatus.QUEUED,
            JobStatus.CANCELLED,
            JobStatus.FAILED,
            JobStatus.PREPARING,
            JobStatus.RUNNING,
        }
    ),
    JobStatus.COMPLETED: frozenset(),
    JobStatus.CANCELLED: frozenset({JobStatus.QUEUED}),
}

TERMINAL = frozenset({JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED})
ACTIVE = frozenset({JobStatus.QUEUED, JobStatus.PREPARING, JobStatus.RUNNING})


def can_transition(current: str | JobStatus, target: str | JobStatus) -> bool:
    try:
        source = JobStatus(str(current))
        destination = JobStatus(str(target))
    except ValueError:
        return False
    return destination in ALLOWED_TRANSITIONS.get(source, frozenset())


def assert_transition(current: str | JobStatus, target: str | JobStatus) -> JobStatus:
    if not can_transition(current, target):
        raise InvalidStateTransition(
            f"Gecersiz durum gecisi: {current} -> {target}",
            detail={
                "from": str(current),
                "to": str(target),
                "allowed": sorted(
                    str(s) for s in ALLOWED_TRANSITIONS.get(JobStatus(str(current)), frozenset())
                ),
            },
        )
    return JobStatus(str(target))


def is_terminal(status: str | JobStatus) -> bool:
    try:
        return JobStatus(str(status)) in TERMINAL
    except ValueError:
        return False


def is_active(status: str | JobStatus) -> bool:
    try:
        return JobStatus(str(status)) in ACTIVE
    except ValueError:
        return False
