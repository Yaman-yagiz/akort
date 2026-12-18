"""RAG jobs: cancellation and the execution lane (GPU if the GPU is idle).

Live (2026-10-09): reranking the top 30 candidates of 649 queries (19,470 pairs)
with bge-reranker-v2-m3 on the CPU took over 6 hours; the job only stopped when
the CPU queue's fixed limit ran out. There was no cancel path, the duration could
not be configured and the job ran on the CPU while the GPU sat idle.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from app.core.errors import ConflictError

from .conftest import requires_docker
from .test_rag_runner_accuracy import _cleanup, _evaluation, _setup


def _index(status: str) -> Any:
    from app.models.rag import RagIndex

    return RagIndex(label="x", model_ref="m", dimensions=4, status=status)


def _rag_evaluation(status: str) -> Any:
    from app.models.rag import RagEvaluation

    return RagEvaluation(top_k=5, status=status)


def test_a_queued_job_is_cancelled_at_once_and_a_running_one_is_asked_to_stop() -> None:
    from app.services import rag

    pending = _index("pending")
    assert rag.request_index_cancel(pending) is False
    assert pending.status == "cancelled"
    assert pending.cancel_requested_at is not None
    assert pending.error_message == "Indeksleme kullanici tarafindan iptal edildi."

    running = _index("running")
    assert rag.request_index_cancel(running) is True
    assert running.status == "running"
    assert running.cancel_requested_at is not None

    queued = _rag_evaluation("queued")
    assert rag.request_evaluation_cancel(queued) is False
    assert queued.status == "cancelled"
    assert rag.request_evaluation_cancel(_rag_evaluation("running")) is True

    for finished in (_index("ready"), _index("failed"), _index("cancelled")):
        with pytest.raises(ConflictError) as caught:
            rag.request_index_cancel(finished)
        assert caught.value.code == "rag_terminal"
    with pytest.raises(ConflictError):
        rag.request_evaluation_cancel(_rag_evaluation("completed"))


def test_every_cancel_sentence_is_translated() -> None:
    from app.services import failure_text

    for text in (
        "Indeksleme kullanici tarafindan iptal edildi.",
        "Retrieval degerlendirmesi kullanici tarafindan iptal edildi.",
    ):
        found = failure_text.recognize(text)
        assert found is not None, text
        assert not found[3]


def test_the_device_is_read_from_the_container_report() -> None:
    from app.workers.rag_runner import reported_device

    assert reported_device({"device": "cuda:0"}) == "cuda"
    assert reported_device({"device": "cpu"}) == "cpu"
    # An (old) image that does not report: no estimate is written.
    assert reported_device({}) is None


async def test_the_lane_follows_the_setting_the_node_and_the_gpu_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.services import nodes, rag
    from app.services.queue import QUEUE_CPU, QUEUE_GPU

    node: dict[str, Any] = {"value": SimpleNamespace(backend="cuda")}
    busy = {"value": False}

    async def current_node(session: Any) -> Any:
        return node["value"]

    async def gpu_lane_busy(session: Any) -> bool:
        return busy["value"]

    monkeypatch.setattr(nodes, "current_node", current_node)
    monkeypatch.setattr(rag, "gpu_lane_busy", gpu_lane_busy)
    monkeypatch.setattr(settings, "unified_memory_single_lane", False)
    monkeypatch.setattr(settings, "rag_device", "auto")

    assert await rag.rag_queue(None) == (QUEUE_GPU, "gpu_idle")  # type: ignore[arg-type]
    busy["value"] = True
    assert await rag.rag_queue(None) == (QUEUE_CPU, "gpu_busy")  # type: ignore[arg-type]
    monkeypatch.setattr(settings, "rag_device", "gpu")
    assert await rag.rag_queue(None) == (QUEUE_GPU, "configured_gpu")  # type: ignore[arg-type]
    monkeypatch.setattr(settings, "rag_device", "cpu")
    assert await rag.rag_queue(None) == (QUEUE_CPU, "configured_cpu")  # type: ignore[arg-type]
    # Apple Silicon (mps) or no node: CPU.
    monkeypatch.setattr(settings, "rag_device", "auto")
    busy["value"] = False
    node["value"] = SimpleNamespace(backend="mps")
    assert await rag.rag_queue(None) == (QUEUE_CPU, "no_cuda")  # type: ignore[arg-type]
    node["value"] = None
    assert await rag.rag_queue(None) == (QUEUE_CPU, "no_cuda")  # type: ignore[arg-type]
    # Spark: every container job in a single lane (GPU queue).
    monkeypatch.setattr(settings, "unified_memory_single_lane", True)
    assert await rag.rag_queue(None) == (QUEUE_GPU, "single_lane")  # type: ignore[arg-type]


async def test_only_the_gpu_lane_on_a_cuda_node_gets_the_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import nodes
    from app.services.queue import QUEUE_CPU, QUEUE_GPU
    from app.workers import rag_runner

    node: dict[str, Any] = {"value": SimpleNamespace(backend="cuda")}

    async def current_node(session: Any) -> Any:
        return node["value"]

    class _Session:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(nodes, "current_node", current_node)
    monkeypatch.setattr(rag_runner, "session_scope", _Session)
    assert await rag_runner.use_gpu({"lane": QUEUE_GPU}) is True
    assert await rag_runner.use_gpu({"lane": QUEUE_CPU}) is False
    assert await rag_runner.use_gpu({}) is False
    node["value"] = SimpleNamespace(backend="mps")
    assert await rag_runner.use_gpu({"lane": QUEUE_GPU}) is False


class _BlockingProvider:
    """A fake provider that waits in `wait` until the cancel signal arrives."""

    def __init__(self) -> None:
        self.specs: list[Any] = []
        self.cancelled: list[tuple[str, int]] = []
        self._stopped = asyncio.Event()

    async def launch(self, spec: Any) -> Any:
        from app.compute.base import LaunchResult

        self.specs.append(spec)
        return LaunchResult(container_id=f"fake-{uuid.uuid4().hex}", started=True)

    async def stream_logs(self, container_id: str) -> AsyncIterator[str]:
        await self._stopped.wait()
        yield "[INFO] iptal edildi"

    async def wait(self, container_id: str) -> Any:
        from app.compute.base import EXIT_CODE_TO_ERROR, RunOutcome

        await self._stopped.wait()
        code, message = EXIT_CODE_TO_ERROR[3]
        return RunOutcome(exit_code=3, error_code=code, error_message=message)

    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:
        self.cancelled.append((container_id, grace_seconds))
        self._stopped.set()

    async def terminate(self, handle: str, *, grace_seconds: int) -> None:
        self._stopped.set()

    async def cleanup(self, container_id: str) -> None:
        return None


@requires_docker
@pytest.mark.integration
async def test_a_running_container_is_stopped_when_cancel_is_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.core.config import settings
    from app.workers import rag_runner

    provider = _BlockingProvider()
    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(rag_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(rag_runner, "CANCEL_POLL_SECONDS", 0.05)
    asked = {"value": False}

    async def cancel_requested() -> bool:
        return asked["value"]

    async def ask_later() -> None:
        await asyncio.sleep(0.2)
        asked["value"] = True

    job_id = uuid.uuid4()
    asker = asyncio.create_task(ask_later())
    with pytest.raises(rag_runner.RagCancelled):
        await asyncio.wait_for(
            rag_runner._run_rag_container(
                job_id=job_id,
                model_ref="BAAI/bge-reranker-v2-m3",
                mode="rerank",
                rows=[{"id": 0, "query": "q", "document": "d"}],
                input_name="pairs.jsonl",
                output_name="scores.jsonl",
                purpose="Degerlendirme (yeniden siralama)",
                gpu=True,
                cancel_requested=cancel_requested,
            ),
            timeout=10,
        )
    await asker
    assert provider.specs[0].gpu_required is True
    assert len(provider.cancelled) == 1
    assert provider.cancelled[0][1] == settings.job_container_stop_grace_seconds
    # No partial output or job directory is left behind.
    assert not (tmp_path / f"rag-{job_id}-rerank").exists()


@requires_docker
@pytest.mark.integration
async def test_a_cancelled_evaluation_ends_cancelled_not_failed(
    monkeypatch: pytest.MonkeyPatch, seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.rag import RagEvaluation
    from app.workers import rag_runner

    setup = await _setup(seeded["project_id"])
    evaluation_id = await _evaluation(seeded["project_id"], setup, 5)

    async def cancelled_container(**kwargs: Any) -> Any:
        # The user cancelled while the container was running.
        async with session_scope() as db:
            record = await db.get(RagEvaluation, evaluation_id)
            assert record is not None
            from app.services.rag import request_evaluation_cancel

            assert request_evaluation_cancel(record) is True
        raise rag_runner.RagCancelled

    monkeypatch.setattr(rag_runner, "_run_rag_container", cancelled_container)
    try:
        result = await rag_runner.run_rag_evaluation({}, str(evaluation_id))
        assert result == {"status": "cancelled"}
        async with session_scope() as db:
            record = await db.get(RagEvaluation, evaluation_id)
            assert record is not None
            assert record.status == "cancelled"
            assert record.results_json == {}
            assert record.finished_at is not None
    finally:
        await _cleanup(setup["corpus_id"])


@requires_docker
@pytest.mark.integration
async def test_the_cancel_endpoints_close_queued_jobs_and_refuse_finished_ones(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    setup = await _setup(seeded["project_id"], ready=False)
    evaluation_setup = await _setup(seeded["project_id"])
    evaluation_id = await _evaluation(seeded["project_id"], evaluation_setup, 5)
    try:
        response = await client.post(
            f"/api/v1/rag/indexes/{setup['index_id']}/cancel", headers=researcher_headers
        )
        assert response.status_code == 200, response.text
        indexes = await client.get(
            f"/api/v1/rag/corpora/{setup['corpus_id']}/indexes", headers=researcher_headers
        )
        index = next(row for row in indexes.json() if row["id"] == str(setup["index_id"]))
        assert index["status"] == "cancelled"
        assert index["cancel_requested_at"] is not None

        response = await client.post(
            f"/api/v1/rag/evaluations/{evaluation_id}/cancel", headers=researcher_headers
        )
        assert response.status_code == 200, response.text
        again = await client.post(
            f"/api/v1/rag/evaluations/{evaluation_id}/cancel", headers=researcher_headers
        )
        assert again.status_code == 409
        assert again.json()["code"] == "rag_terminal"
        detail = await client.get(
            f"/api/v1/rag/evaluations/{evaluation_id}", headers=researcher_headers
        )
        assert detail.json()["status"] == "cancelled"
        assert detail.json()["failure"]["code"] == "rag_evaluation_cancelled"
    finally:
        await _cleanup(setup["corpus_id"])
        await _cleanup(evaluation_setup["corpus_id"])
