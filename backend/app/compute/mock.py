"""`mock` ComputeProvider (Section 6.6).

It does NOT REPLACE the real runner; it is a separate implementation of equal
quality. Purpose: to test the UI and orchestration flow end to end on a machine
without a GPU.

- Replays, time-scaled, a pre-recorded event stream taken from a real run
  (fixture JSONL).
- Sends events over the SAME contract as the real container:
  `POST {PLATFORM_API_URL}/internal/runs/{run_id}/events`, Bearer job token.
- Really writes checkpoints to MinIO, so retention, download and
  export flows can be tested too.
- The runs it produces are marked `is_mock=true`, shown with a "DEMO" badge in the
  UI, and CANNOT be promoted to the registry.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from app.compute.base import (
    EXIT_CANCELLED,
    EXIT_CODE_TO_ERROR,
    EXIT_SUCCESS,
    ComputeProvider,
    GpuSample,
    LaunchResult,
    NodeInfo,
    RunOutcome,
    RunSpec,
)
from app.core.config import settings
from app.core.logging import get_logger
from app.core.paths import fixture_dir as find_fixture_dir
from app.services import storage
from app.services.mlflow_client import log_metric

log = get_logger(__name__)

FIXTURE_ENV_VAR = "MOCK_FIXTURE_DIR"

# The fixture is replayed sped up, not in real time.
DEFAULT_TIME_SCALE = 0.02
MIN_STEP_DELAY = 0.01


def fixture_dir() -> Path:
    resolved = find_fixture_dir()
    if resolved is None:
        raise FileNotFoundError(
            "Mock fixture dizini bulunamadi. MOCK_FIXTURE_DIR tanimlayin veya "
            "scripts/record_mock_fixture.py ile uretin."
        )
    return resolved


def fixture_for_template(template_key: str) -> Path:
    path = fixture_dir() / f"{template_key}.jsonl"
    if path.exists():
        return path
    fallback = fixture_dir() / "llm-sft-lora.jsonl"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        f"Mock fixture bulunamadi: {path}. scripts/record_mock_fixture.py ile uretin."
    )


class _MockRun:
    """State of a single mock run."""

    def __init__(self, spec: RunSpec, events: list[dict[str, Any]], time_scale: float) -> None:
        self.spec = spec
        self.events = events
        self.time_scale = time_scale
        self.cancel_event = asyncio.Event()
        self.log_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.outcome: RunOutcome | None = None
        self.task: asyncio.Task[None] | None = None
        self.vram_used_mb = 0
        self.utilization = 0.0


class MockProvider(ComputeProvider):
    kind = "mock"

    def __init__(self, *, time_scale: float | None = None) -> None:
        self._runs: dict[str, _MockRun] = {}
        self._time_scale = (
            time_scale
            if time_scale is not None
            else float(os.environ.get("MOCK_TIME_SCALE", DEFAULT_TIME_SCALE))
        )

    async def describe_node(self) -> NodeInfo:
        return NodeInfo(
            hostname=os.environ.get("NODE_HOSTNAME", "mock-node-0"),
            gpu_model="Mock GPU (8 GB) - DEMO",
            gpu_count=1,
            vram_total_mb=settings.gpu_vram_total_mb,
            cpu_cores=os.cpu_count(),
            ram_total_mb=16384,
            driver_version="mock-0.0",
            cuda_version="mock",
            meta={"mock": True},
        )

    async def launch(self, spec: RunSpec) -> LaunchResult:
        path = fixture_for_template(spec.template_key)
        events = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        run = _MockRun(spec, events, self._time_scale)
        container_id = f"mock-{spec.run_id}"
        self._runs[container_id] = run
        run.task = asyncio.create_task(self._play(run))
        log.info(
            "mock.launched",
            run_id=str(spec.run_id),
            fixture=path.name,
            events=len(events),
            time_scale=self._time_scale,
        )
        return LaunchResult(
            container_id=container_id,
            started=True,
            detail={"fixture": path.name, "event_count": len(events)},
        )

    # --- Playback ----------------------------------------------------------

    async def _post_event(self, spec: RunSpec, payload: dict[str, Any]) -> None:
        """Sends events over the same contract as the real container."""
        url = f"{settings.platform_api_url}/internal/runs/{spec.run_id}/events"
        headers = {"Authorization": f"Bearer {spec.job_token}"}
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(url, json=payload, headers=headers)
                if response.status_code >= 400:
                    log.warning(
                        "mock.event_rejected",
                        status=response.status_code,
                        body=response.text[:200],
                    )
        except Exception as exc:
            log.warning("mock.event_post_failed", error=str(exc))

    async def _write_checkpoint(self, spec: RunSpec, step: int) -> dict[str, Any]:
        """Writes a real (small) checkpoint to MinIO."""
        prefix = f"runs/{spec.run_id}/checkpoints/step-{step}"
        adapter_bytes = json.dumps(
            {
                "mock": True,
                "step": step,
                "note": "DEMO checkpoint - gercek agirlik icermez.",
            },
            ensure_ascii=False,
        ).encode()
        manifest = {
            "step": step,
            "is_mock": True,
            "files": ["adapter_model.json", "manifest.json"],
            "template": spec.template_key,
        }
        await storage.put_bytes(
            settings.s3_bucket_artifacts,
            f"{prefix}/adapter_model.json",
            adapter_bytes,
            content_type="application/json",
        )
        await storage.put_bytes(
            settings.s3_bucket_artifacts,
            f"{prefix}/manifest.json",
            json.dumps(manifest, ensure_ascii=False).encode(),
            content_type="application/json",
        )
        return {"prefix": prefix, "size_bytes": len(adapter_bytes) + 200}

    async def _write_samples(self, spec: RunSpec, step: int, samples: list[dict[str, Any]]) -> str:
        """Writes generation samples as artifacts (Section 7.3c)."""
        key = f"runs/{spec.run_id}/samples/step-{step}.jsonl"
        payload = "\n".join(
            json.dumps({"step": step, **sample}, ensure_ascii=False) for sample in samples
        )
        await storage.put_bytes(
            settings.s3_bucket_artifacts,
            key,
            (payload + "\n").encode(),
            content_type="application/x-ndjson",
        )
        return key

    async def _play(self, run: _MockRun) -> None:
        spec = run.spec
        previous_ts = 0.0
        try:
            for event in run.events:
                if run.cancel_event.is_set():
                    await self._emit_cancellation(run)
                    return

                ts = float(event.get("_t", previous_ts))
                delay = max(MIN_STEP_DELAY, (ts - previous_ts) * run.time_scale)
                previous_ts = ts
                try:
                    async with asyncio.timeout(delay):
                        await run.cancel_event.wait()
                    await self._emit_cancellation(run)
                    return
                except TimeoutError:
                    pass

                payload = {k: v for k, v in event.items() if not k.startswith("_")}
                event_type = payload.get("type")

                if event_type == "log":
                    await run.log_queue.put(str(payload.get("message", "")))
                    continue

                if event_type == "telemetry":
                    run.vram_used_mb = int(payload.get("vram_used_mb", run.vram_used_mb))
                    run.utilization = float(payload.get("utilization", run.utilization))
                    continue

                if event_type == "checkpoint":
                    written = await self._write_checkpoint(spec, int(payload.get("step", 0)))
                    payload["path"] = written["prefix"]
                    payload["size_bytes"] = written["size_bytes"]

                if event_type == "sample_generation":
                    # Writes the real generation samples from the fixture to MinIO.
                    samples = payload.pop("samples", [])
                    key = await self._write_samples(spec, int(payload.get("step", 0)), samples)
                    payload["artifact_key"] = key
                    payload["count"] = len(samples)

                if event_type == "metric" and spec.mlflow_run_id:
                    # The real container writes metrics to MLflow itself; the mock
                    # leaves the same traces (Section 6.6).
                    await log_metric(
                        spec.mlflow_run_id,
                        str(payload.get("key", "metric")),
                        float(payload.get("value", 0.0)),
                        step=int(payload.get("step", 0)),
                    )

                await self._post_event(spec, payload)
                await run.log_queue.put(
                    f"[mock] {event_type} {json.dumps(payload, ensure_ascii=False)[:160]}"
                )

            run.outcome = RunOutcome(exit_code=EXIT_SUCCESS)
        except asyncio.CancelledError:
            run.outcome = RunOutcome(
                exit_code=EXIT_CANCELLED,
                error_code="cancelled",
                error_message="Mock calistirma iptal edildi.",
            )
            raise
        except Exception as exc:
            log.exception("mock.play_failed", error=str(exc))
            run.outcome = RunOutcome(exit_code=1, error_code="runtime", error_message=str(exc))
        finally:
            await run.log_queue.put(None)

    async def _emit_cancellation(self, run: _MockRun) -> None:
        """Cancel contract: the last checkpoint is written, then exit with code 3."""
        step = run.spec.config.get("_last_step", 0)
        written = await self._write_checkpoint(run.spec, int(step) or 1)
        await self._post_event(
            run.spec,
            {
                "type": "checkpoint",
                "step": int(step) or 1,
                "path": written["prefix"],
                "size_bytes": written["size_bytes"],
                "reason": "cancellation",
            },
        )
        await self._post_event(run.spec, {"type": "stage", "stage": "saving"})
        error_code, message = EXIT_CODE_TO_ERROR[EXIT_CANCELLED]
        run.outcome = RunOutcome(
            exit_code=EXIT_CANCELLED, error_code=error_code, error_message=message
        )
        await run.log_queue.put("[mock] SIGTERM alindi, checkpoint yazildi, exit 3.")

    # --- Interface ---------------------------------------------------------

    async def image_fingerprint(self, image_ref: str) -> dict[str, Any]:
        """The mock runs no image; there is NO identity to resolve.

        Returning a made-up digest would skew the reproducibility verdict the wrong
        way: a mock run would get the "reproducible" stamp.
        It says the identity cannot be resolved, and the verdict follows from that.
        """
        return {
            "ref": image_ref,
            "resolved": False,
            "reason": "mock saglayici konteyner calistirmaz",
        }

    async def stream_logs(self, container_id: str) -> AsyncIterator[str]:
        run = self._runs.get(container_id)
        if run is None:
            return
        while True:
            line = await run.log_queue.get()
            if line is None:
                break
            yield line

    async def wait(self, container_id: str) -> RunOutcome:
        run = self._runs.get(container_id)
        if run is None:
            return RunOutcome(exit_code=1, error_code="runtime", error_message="Run bulunamadi.")
        if run.task is not None:
            # A cancelled task is normal; the result is carried in `outcome`.
            with contextlib.suppress(asyncio.CancelledError):
                await run.task
        return run.outcome or RunOutcome(exit_code=EXIT_SUCCESS)

    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:
        run = self._runs.get(container_id)
        if run is None:
            return
        run.cancel_event.set()
        if run.task is not None:
            try:
                async with asyncio.timeout(grace_seconds):
                    await asyncio.shield(run.task)
            except TimeoutError:
                # Force-stop if it does not exit within 120 s (Section 6.1).
                log.warning("mock.grace_expired_killing", container_id=container_id)
                run.task.cancel()
            except asyncio.CancelledError:
                log.info("mock.cancel_await_interrupted", container_id=container_id)

    async def cleanup(self, container_id: str) -> None:
        self._runs.pop(container_id, None)

    async def sample_gpu(self, device_index: int | None = None) -> GpuSample | None:
        # Mirror the telemetry of the most recently started active run.
        active = [r for r in self._runs.values() if r.outcome is None]
        used = active[-1].vram_used_mb if active else 0
        utilization = active[-1].utilization if active else 0.0
        return GpuSample(
            vram_used_mb=used,
            vram_total_mb=settings.gpu_vram_total_mb,
            utilization_percent=utilization,
            temperature_c=45.0 + utilization * 0.35,
            power_watts=25.0 + utilization * 0.9,
            throttling=False,
        )
