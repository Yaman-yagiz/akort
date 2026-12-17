"""Hub yayininin ayni anda actigi yukleme baglantisi (HUB_UPLOAD_CONCURRENCY).

Canli 2026-12-17 (BILGE 9B, ~6 MB/s ofis WiFi'i): hf_xet kendi ayarinda 56
baglanti acti, paketler zaman asimina ugrayip yeniden gonderildi ve yayin
0,2 MB/s'ye dustu. 4 baglantiyla ayni hat ~5 MB/s verdi. Sinir artik elle
hazirlanmis bir imajda degil, platform ayarinda: yeniden kurulumda kaybolmaz.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest
from app.compute.base import RunSpec
from app.core.config import Settings, settings
from app.models.enums import ExportTarget
from app.services import exports as export_service
from pydantic import ValidationError

from .conftest import requires_docker

CAP = "HF_XET_FIXED_UPLOAD_CONCURRENCY"


def test_a_hub_publish_is_capped_at_four_connections_by_default() -> None:
    assert Settings().hub_upload_concurrency == 4
    assert export_service.export_environment(ExportTarget.HF_HUB) == {CAP: "4"}


@pytest.mark.parametrize("target", [t for t in ExportTarget if t != ExportTarget.HF_HUB])
def test_exports_that_do_not_upload_get_no_cap(target: ExportTarget) -> None:
    assert export_service.export_environment(target) == {}


def test_the_cap_follows_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "hub_upload_concurrency", 16)
    assert export_service.export_environment(ExportTarget.HF_HUB) == {CAP: "16"}


def test_zero_leaves_the_choice_to_the_upload_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "hub_upload_concurrency", 0)
    assert export_service.export_environment(ExportTarget.HF_HUB) == {}


def test_a_blank_value_means_the_default() -> None:
    assert Settings(hub_upload_concurrency="  ").hub_upload_concurrency == 4


@pytest.mark.parametrize("value", [-1, 65])
def test_an_out_of_range_value_fails_at_startup(value: int) -> None:
    with pytest.raises(ValidationError, match="hub_upload_concurrency"):
        Settings(hub_upload_concurrency=value)


def test_the_publish_image_pins_the_client_that_reads_the_variable() -> None:
    """Degisken adi hf_xet'e aittir; surum kayarsa sinir sessizce yok sayilabilir."""
    dockerfile = Path(__file__).resolve().parents[2] / "training/export/Dockerfile.hfhub"
    assert "hf_xet==" in dockerfile.read_text(encoding="utf-8")


@pytest.mark.integration
@requires_docker
async def test_the_runner_hands_the_cap_to_the_publish_job_only(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.compute.mock import MockProvider
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.model import FineTunedModel, ModelVersion
    from app.models.outputs import ExportJob
    from app.workers import export_runner

    class Capturing(MockProvider):
        """Spec'i saklar ve baslatmayi reddeder: konteyner gerekmez."""

        def __init__(self) -> None:
            super().__init__()
            self.specs: list[RunSpec] = []

        async def launch(self, spec: RunSpec) -> Any:
            self.specs.append(spec)
            raise RuntimeError("yalnizca spec kaydedilir")

    async with session_scope() as session:
        model = FineTunedModel(
            project_id=seeded["project_id"],
            name=f"hubcap-{uuid.uuid4().hex[:6]}",
            task_type="llm-sft",
            modality="text",
        )
        session.add(model)
        await session.flush()
        version = ModelVersion(fine_tuned_model_id=model.id, version_no=1, status="draft")
        session.add(version)
        await session.flush()
        ids = {}
        for target in (ExportTarget.HF_HUB, ExportTarget.ADAPTER_ONLY):
            job = ExportJob(
                project_id=seeded["project_id"],
                model_version_id=version.id,
                target=str(target),
                status="queued",
                queued_at=utcnow(),
                config_json={},
            )
            session.add(job)
            await session.flush()
            ids[target] = job.id

    async def fake_spec(session: Any, job: Any) -> dict[str, Any]:
        return {"output_prefix": f"exports/{job.model_version_id}/{job.target}/{job.id}"}

    provider = Capturing()
    monkeypatch.setattr(export_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(export_service, "build_export_spec", fake_spec)
    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "hub_upload_concurrency", 6)

    for target in (ExportTarget.HF_HUB, ExportTarget.ADAPTER_ONLY):
        result = await export_runner.run_export_job({}, str(ids[target]))
        assert result == {"status": "failed"}, (target, result)

    hub, adapter = provider.specs
    assert hub.env == {CAP: "6"}
    assert CAP not in adapter.env
