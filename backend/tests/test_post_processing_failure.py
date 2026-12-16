"""Son-islem cokmesi hukmu dusurmemeli (B4).

Gercek olay: bir ASR kosusu WER/CER uretti ve konteyner 0 ile cikti.
Ardindan `_write_back_vram_profile` icinde `KeyError: 'seq'` atti.
`_finalize`in tamami TEK transaction oldugu icin durum degisikligi de
geri alindi: job `running` kaldi, 90 saniye sonra orphan supurucusu
devraldi ve kullaniciya sunu soyledi:

    "Worker heartbeat'i kesildi. Son checkpoint'ten devam edebilirsiniz."

Iki ifade de yanlisti. Worker yasiyordu; egitim basariliydi. Gercek
istisna hicbir yere yazilmadi - ne job'a, ne olaya, ne de arayuze.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


@dataclass
class _Outcome:
    exit_code: int
    error_message: str | None = None


class _Provider:
    """Konteyner zaten bitti; `_finalize` saglayiciya dokunmaz."""

    kind = "mock"


async def _make_running_job(project_id: uuid.UUID, template_key: str = "text-classification"):
    from app.db.session import session_scope
    from app.models.enums import JobStatus
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"b4-{uuid.uuid4().hex[:6]}",
            template_key=template_key,
            config_json={"seed": 42, "per_device_batch_size": 1},
            status=str(JobStatus.RUNNING),
            stage="training",
            provider_kind="mock",
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42, peak_vram_mb=4096)
        session.add(run)
        await session.flush()
        return job.id, run.id


async def _load_job(job_id: uuid.UUID):
    from app.db.session import session_scope
    from app.models.training import TrainingJob
    from sqlalchemy import select

    async with session_scope() as session:
        return (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()


async def test_a_crash_after_training_does_not_erase_the_verdict(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Olayin birebir tekrari: VRAM profili yaziminda KeyError."""
    from app.models.enums import JobStatus
    from app.workers import runner

    job_id, run_id = await _make_running_job(seeded["project_id"])

    async def exploding(*args: Any, **kwargs: Any) -> None:
        raise KeyError("seq")

    monkeypatch.setattr(runner, "_write_back_vram_profile", exploding)

    result = await runner._finalize(
        job_id, run_id, uuid.uuid4(), _Outcome(exit_code=0), tmp_path, _Provider(), "c0ffee"
    )

    job = await _load_job(job_id)
    # Konteyner 0 ile cikti; bu bir olgudur ve kaydi tutulmustur.
    assert job.status == str(JobStatus.COMPLETED)
    assert job.finished_at is not None
    assert result["status"] == str(JobStatus.COMPLETED)


async def test_the_real_exception_reaches_the_user(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Eskiden `KeyError: 'seq'` hicbir yere yazilmiyordu."""
    from app.models.enums import JobErrorCode
    from app.workers import runner

    job_id, run_id = await _make_running_job(seeded["project_id"])

    async def exploding(*args: Any, **kwargs: Any) -> None:
        raise KeyError("seq")

    monkeypatch.setattr(runner, "_write_back_vram_profile", exploding)
    await runner._finalize(
        job_id, run_id, uuid.uuid4(), _Outcome(exit_code=0), tmp_path, _Provider(), "c0ffee"
    )

    job = await _load_job(job_id)
    assert job.error_code == str(JobErrorCode.POST_PROCESSING)
    assert "KeyError" in (job.error_message or "")
    # Hangi adim oldugu da yazili olmali: "son-islem dustu" tek basina
    # kullaniciya ne yapacagini soylemez.
    assert runner.POST_STEP_VRAM in (job.error_message or "")

    # API'de ozet koddan (arayuz dilinde kurulur), istisna AYRI ham ciktida.
    from app.schemas.failure import failure_out

    failure = failure_out("training", job.error_message, job.error_code)
    assert failure is not None
    assert failure.code == "post_processing"
    assert failure.output is not None
    assert "KeyError" in failure.output and runner.POST_STEP_VRAM in failure.output


async def test_the_failure_is_also_an_event_on_the_timeline(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.db.session import session_scope
    from app.models.training import JobEvent
    from app.workers import runner
    from sqlalchemy import select

    job_id, run_id = await _make_running_job(seeded["project_id"])

    async def exploding(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("s3 erisilemedi")

    monkeypatch.setattr(runner, "_archive_logs", exploding)
    await runner._finalize(
        job_id, run_id, uuid.uuid4(), _Outcome(exit_code=0), tmp_path, _Provider(), "c0ffee"
    )

    async with session_scope() as session:
        events = list(
            (
                await session.execute(
                    select(JobEvent).where(JobEvent.job_id == job_id, JobEvent.type == "error")
                )
            ).scalars()
        )
    assert len(events) == 1
    payload = events[0].payload_json
    assert payload["steps"] == [runner.POST_STEP_LOG_ARCHIVE]
    assert "s3 erisilemedi" in payload["detail"]


async def test_one_failed_step_does_not_skip_the_others(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Adimlar birbirinden bagimsiz.

    Tek bir `try` blogu bunu yapmaz: ilk istisna kalan adimlari sessizce
    atlar ve kullanici eksigi ancak aramaya cikarsa fark eder.
    """
    from app.workers import runner

    reached: list[str] = []

    async def exploding_repro(*args: Any, **kwargs: Any) -> None:
        raise OSError("git yok")

    async def record_vram(*args: Any, **kwargs: Any) -> None:
        reached.append("vram")

    async def record_version(*args: Any, **kwargs: Any) -> None:
        reached.append("version")

    monkeypatch.setattr(runner, "build_repro_package", exploding_repro)
    monkeypatch.setattr(runner, "_write_back_vram_profile", record_vram)
    monkeypatch.setattr(runner, "_create_draft_model_version", record_version)

    job_id, run_id = await _make_running_job(seeded["project_id"])
    await runner._finalize(
        job_id, run_id, uuid.uuid4(), _Outcome(exit_code=0), tmp_path, _Provider(), "c0ffee"
    )

    assert reached == ["vram", "version"]
    job = await _load_job(job_id)
    assert runner.POST_STEP_REPRO in (job.error_message or "")


async def test_the_container_error_is_not_overwritten(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Iki hata da dogruysa ikisi de gosterilir.

    Konteynerin kendi hatasi kullanicinin asil aradigi seydir; son-islem
    notu onun yerine gecmemeli.
    """
    from app.models.enums import JobErrorCode, JobStatus
    from app.workers import runner

    job_id, run_id = await _make_running_job(seeded["project_id"])

    async def exploding(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("arsiv yazilamadi")

    monkeypatch.setattr(runner, "_archive_logs", exploding)
    await runner._finalize(
        job_id,
        run_id,
        uuid.uuid4(),
        _Outcome(exit_code=1, error_message="CUDA error: device-side assert"),
        tmp_path,
        _Provider(),
        "c0ffee",
    )

    job = await _load_job(job_id)
    assert job.status == str(JobStatus.FAILED)
    assert job.error_code == str(JobErrorCode.RUNTIME)  # konteynerin kodu korunur
    assert "device-side assert" in job.error_message
    assert "arsiv yazilamadi" in job.error_message


async def test_the_orphan_sweeper_never_sees_a_post_processing_crash(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Yanlis teshisin kaynagini dogrudan olcer.

    Supurucu yalnizca `running`/`preparing` isleri toplar. Hukum
    yazildigi icin bu job artik terminal - supurucunun goreceigi bir sey
    yok.
    """
    from app.models.enums import JobStatus
    from app.services.orphan import sweep_orphaned_jobs
    from app.workers import runner

    job_id, run_id = await _make_running_job(seeded["project_id"])

    async def exploding(*args: Any, **kwargs: Any) -> None:
        raise KeyError("seq")

    monkeypatch.setattr(runner, "_write_back_vram_profile", exploding)
    await runner._finalize(
        job_id, run_id, uuid.uuid4(), _Outcome(exit_code=0), tmp_path, _Provider(), "c0ffee"
    )

    await sweep_orphaned_jobs()
    job = await _load_job(job_id)
    assert job.status == str(JobStatus.COMPLETED)
    assert "heartbeat" not in (job.error_message or "").lower()


async def test_a_clean_run_carries_no_error_at_all(seeded: dict[str, Any], tmp_path: Path) -> None:
    """Regresyon kalkani: koruma her kosuya uyari basmamali."""
    from app.models.enums import JobStatus
    from app.workers import runner

    job_id, run_id = await _make_running_job(seeded["project_id"])
    result = await runner._finalize(
        job_id, run_id, uuid.uuid4(), _Outcome(exit_code=0), tmp_path, _Provider(), "c0ffee"
    )

    job = await _load_job(job_id)
    assert job.status == str(JobStatus.COMPLETED)
    assert job.error_code is None
    assert job.error_message is None
    assert result["post_processing_failures"] == []


async def _load_run(run_id: uuid.UUID):
    from app.db.session import session_scope
    from app.models.training import TrainingRun

    async with session_scope() as session:
        return await session.get(TrainingRun, run_id)


async def test_the_end_of_post_processing_is_marked_after_every_step(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Hukum olayi son-islemden ONCE yayimlanir; bittigini `post_processed_at` soyler.

    Canli (Arch, 2026-10-25): kosu sayfasi versiyonu hukum aninda soruyor,
    versiyon henuz yazilmadigi icin sayfa yenilenene kadar "versiyon yok"
    gosteriyordu. Isaret, model versiyonu adimindan SONRA yazilmali.
    """
    from app.workers import runner

    job_id, run_id = await _make_running_job(seeded["project_id"])
    marked_during_version: list[object] = []
    published: list[dict[str, Any]] = []

    async def record_version(session: Any, job: Any, run: Any) -> None:
        marked_during_version.append(run.post_processed_at)

    async def record_publish(channel: str, payload: dict[str, Any]) -> None:
        if channel == runner.run_channel(str(run_id)):
            published.append(payload)

    monkeypatch.setattr(runner, "_create_draft_model_version", record_version)
    monkeypatch.setattr(runner, "publish", record_publish)
    await runner._finalize(
        job_id, run_id, uuid.uuid4(), _Outcome(exit_code=0), tmp_path, _Provider(), "c0ffee"
    )

    assert marked_during_version == [None]
    run = await _load_run(run_id)
    assert run.post_processed_at is not None
    types = [event["type"] for event in published]
    assert types[0] == "status" and types[-1] == "post_processed", types
    assert published[-1]["status"] == "completed"
    assert published[-1]["failures"] == []


async def test_a_failed_step_still_ends_post_processing_and_names_the_step(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Basarisiz adim da son-islemi bitirir: arayuz beklemeyi birakip hatayi gosterir."""
    from app.workers import runner

    job_id, run_id = await _make_running_job(seeded["project_id"])
    published: list[dict[str, Any]] = []

    async def exploding(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("s3 erisilemedi")

    async def record_publish(channel: str, payload: dict[str, Any]) -> None:
        if channel == runner.run_channel(str(run_id)):
            published.append(payload)

    monkeypatch.setattr(runner, "_archive_logs", exploding)
    monkeypatch.setattr(runner, "publish", record_publish)
    await runner._finalize(
        job_id, run_id, uuid.uuid4(), _Outcome(exit_code=0), tmp_path, _Provider(), "c0ffee"
    )

    run = await _load_run(run_id)
    assert run.post_processed_at is not None
    assert published[-1]["type"] == "post_processed"
    assert published[-1]["failures"] == [runner.POST_STEP_LOG_ARCHIVE]
