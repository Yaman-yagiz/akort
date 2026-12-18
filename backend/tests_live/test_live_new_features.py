"""Live: features added in October 2026, independent of the install (Mac and DGX Spark).

`make spark-check` also runs this module on the Spark (docs/hardware/dgx-spark.tr.md §8 E).
It passed on the Mac; what differs on NVIDIA are the engine paths:
  - embedding / reranking session: a local process on the Mac, on NVIDIA the
    `akort/rag-index:1` container (ADR-0016)
  - instruction probe: transformers on the Mac, a vLLM session on NVIDIA
  - instruction-following guard: generation inside training, bf16 / 4-bit on CUDA
  - queue priority: start order of the jobs waiting for the single GPU slot
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import Any

import pytest

from .conftest import Api, skip_when_host_ram_short, wait_job, wait_until
from .test_live_inference import BASE_KEY, READY_TIMEOUT, _base_model, _dataset

EMBED_KEY = "bge-m3"
RERANK_KEY = "bge-reranker-v2-m3"


@pytest.fixture(scope="module")
def project(qa_project: Callable[..., dict[str, Any]], researcher: Api) -> dict[str, Any]:
    options = researcher.ok(researcher.get("/v1/inference/options"))
    if not options["supported"]:
        pytest.skip(f"no inference on this install: {options['reason']}")
    return qa_project("yeni-ozellikler")


def _session(api: Api, project_id: str, key: str, name: str, **extra: Any) -> dict[str, Any]:
    created = api.ok(
        api.post(
            "/v1/inference/sessions",
            json={
                "project_id": project_id,
                "name": f"{name} {uuid.uuid4().hex[:4]}",
                "base_model_id": _base_model(api, key)["id"],
                "ttl_minutes": 30,
                **extra,
            },
        ),
        201,
    )

    def probe() -> dict[str, Any] | None:
        row = api.ok(api.get(f"/v1/inference/sessions/{created['id']}"))
        if row["status"] == "failed":
            skip_when_host_ram_short(row["error_code"], row["error_message"])
        assert row["status"] != "failed", f"{row['error_code']} {row['error_message']}"
        return row if row["status"] == "ready" else None

    return wait_until(probe, timeout=READY_TIMEOUT, interval=3, what=f"{key} session")


@pytest.fixture
def stop_after(researcher: Api) -> Iterator[list[str]]:
    ids: list[str] = []
    yield ids
    for session_id in ids:
        researcher.post(f"/v1/inference/sessions/{session_id}/stop")


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def test_embedding_and_reranking_sessions_serve_their_engines(
    researcher: Api, project: dict[str, Any], stop_after: list[str]
) -> None:
    embed = _session(researcher, project["id"], EMBED_KEY, "qa gomme")
    stop_after.append(embed["id"])
    assert embed["engine"] == "pooling" and embed["source_json"]["pooling_mode"] == "embed"
    vectors = [
        row["embedding"]
        for row in researcher.ok(
            researcher.post(
                f"/v1/inference/sessions/{embed['id']}/v1/embeddings",
                json={
                    "input": [
                        "Kira sözleşmesinin feshi",
                        "Kiracının sözleşmeyi sona erdirmesi",
                        "Uzay mekiğinin fırlatılması",
                    ]
                },
            )
        )["data"]
    ]
    assert len(vectors[0]) == 1024
    assert _cosine(vectors[0], vectors[1]) > _cosine(vectors[0], vectors[2])
    # An embedding session does not generate text.
    chat = researcher.post(
        f"/v1/inference/sessions/{embed['id']}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "x"}]},
    )
    assert chat.status_code == 409 and chat.json()["code"] == "inference_wrong_engine"

    rerank = _session(researcher, project["id"], RERANK_KEY, "qa yeniden siralama")
    stop_after.append(rerank["id"])
    scored = researcher.ok(
        researcher.post(
            f"/v1/inference/sessions/{rerank['id']}/v1/rerank",
            json={
                "query": "Kiracı sözleşmeyi nasıl feshedebilir?",
                "documents": [
                    "Tapu harcı alıcıya aittir.",
                    "Kiracı fesih bildirimini yazılı yapar.",
                ],
            },
        )
    )["results"]
    assert scored[0]["index"] == 1


def test_grounding_flags_a_number_that_is_not_in_the_sources(researcher: Api) -> None:
    body = researcher.ok(
        researcher.post(
            "/v1/rag/grounding",
            json={
                "answer": "Tüketicinin cayma hakkı 8 yıldır.",
                "contexts": ["Kiracı fesih bildirimini 30 gün önceden yazılı yapar."],
            },
        )
    )
    assert body["unsupported_numbers"] == ["8"]


def test_instruction_probe_runs_and_open_sessions_reserve_training_memory(
    researcher: Api, project: dict[str, Any], stop_after: list[str]
) -> None:
    session = _session(
        researcher,
        project["id"],
        BASE_KEY,
        "qa sinama",
        config={"max_model_len": 2048, "gpu_memory_utilization": 0.3},
    )
    stop_after.append(session["id"])
    run = researcher.ok(
        researcher.post(f"/v1/inference/sessions/{session['id']}/instruction-probes"), 201
    )

    def finished() -> dict[str, Any] | None:
        row = researcher.ok(researcher.get(f"/v1/inference/instruction-probes/{run['id']}"))
        return row if row["status"] in {"completed", "failed"} else None

    done = wait_until(finished, timeout=900, interval=5, what="instruction probe")
    assert done["status"] == "completed", done.get("error_message")
    assert done["summary_json"]["total"] == 12 and done["summary_json"]["failed_requests"] == 0

    # While a session is open, the training preflight subtracts the memory it holds.
    version_id = _dataset(
        researcher,
        project["id"],
        [{"instruction": f"Soru {i}?", "output": f"Cevap {i}."} for i in range(40)],
        name=f"qa-onkontrol-{uuid.uuid4().hex[:4]}",
        dataset_format="instruction",
        modality="text",
        task_type="llm-sft",
    )
    preflight = researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={
                "project_id": project["id"],
                "template_key": "llm-sft-lora",
                "config": {"max_steps": 5},
                "dataset_version_id": version_id,
                "base_model_id": _base_model(researcher, BASE_KEY)["id"],
            },
        )
    )
    assert preflight["vram"]["reserved_by_sessions_mb"] > 0
    assert "inference_sessions_reserve_memory" in {i["code"] for i in preflight["issues"]}


def test_the_instruction_guard_measures_inside_training(
    researcher: Api, project: dict[str, Any]
) -> None:
    """Generation runs in the training process; on a drop, the state that passed the guard stays."""
    base = _base_model(researcher, BASE_KEY)["id"]
    # Single-pattern data without instructions: a high learning rate breaks instruction following.
    version_id = _dataset(
        researcher,
        project["id"],
        [
            {"instruction": f"{i}. maddenin konusu nedir?", "output": f"Madde {i} usulü düzenler."}
            for i in range(120)
        ],
        name=f"qa-koruma-{uuid.uuid4().hex[:4]}",
        dataset_format="instruction",
        modality="text",
        task_type="llm-sft",
    )
    config = {
        "max_steps": 40,
        "learning_rate": 0.0005,
        "eval_every_n_steps": 40,
        "save_every_n_steps": 40,
        "sample_every_n_steps": 0,
        "instruction_guard": "stop",
        "instruction_guard_max_drop": 0,
        "instruction_guard_every_n_steps": 10,
        "retention": {"keep_best_n": 1, "keep_last_n": 4},
    }
    body = {
        "project_id": project["id"],
        "template_key": "llm-sft-lora",
        "config": config,
        "dataset_version_id": version_id,
        "base_model_id": base,
    }
    preview = researcher.ok(
        researcher.post(
            "/v1/training/tokenization-preview",
            json={
                "template_key": "llm-sft-lora",
                "config": config,
                "dataset_version_id": version_id,
                "base_model_id": base,
                "sample_count": 1,
            },
        )
    )
    job = researcher.ok(
        researcher.post(
            "/v1/training/jobs",
            json={
                **body,
                "name": "qa-koruma",
                "tokenization_preview_fingerprint": preview["fingerprint"],
            },
        ),
        201,
    )
    job = wait_job(researcher, job["id"])
    if job["status"] == "failed":
        skip_when_host_ram_short(job.get("error_code"), job.get("error_message"))
    assert job["status"] == "completed", (job.get("error_code"), job.get("error_message"))
    run = job["run"]
    series = {
        s["key"]: s["points"]
        for s in researcher.ok(researcher.get(f"/v1/runs/{run['id']}/metrics"))
    }
    points = series.get("eval/instruction_pass_rate") or []
    assert len(points) >= 2, "the baseline and at least one measurement must be written"
    assert points[0]["step"] == 0
    checkpoints = researcher.ok(researcher.get(f"/v1/runs/{run['id']}/checkpoints"))
    # Whether it stopped or finished, at least one checkpoint is kept.
    assert checkpoints, "the protected run left no checkpoint"


def test_a_smaller_priority_value_starts_first(researcher: Api, project: dict[str, Any]) -> None:
    """There is one GPU slot (max_jobs=1): of the queued jobs, the smaller priority starts first."""
    base = _base_model(researcher, BASE_KEY)["id"]
    version_id = _dataset(
        researcher,
        project["id"],
        [{"instruction": f"Soru {i}?", "output": f"Cevap {i}."} for i in range(40)],
        name=f"qa-oncelik-{uuid.uuid4().hex[:4]}",
        dataset_format="instruction",
        modality="text",
        task_type="llm-sft",
    )
    config = {
        "max_steps": 3,
        "eval_every_n_steps": 1000,
        "save_every_n_steps": 1000,
        "sample_every_n_steps": 0,
    }
    preview = researcher.ok(
        researcher.post(
            "/v1/training/tokenization-preview",
            json={
                "template_key": "llm-sft-lora",
                "config": config,
                "dataset_version_id": version_id,
                "base_model_id": base,
                "sample_count": 1,
            },
        )
    )

    def start(name: str, priority: int) -> dict[str, Any]:
        job: dict[str, Any] = researcher.ok(
            researcher.post(
                "/v1/training/jobs",
                json={
                    "project_id": project["id"],
                    "template_key": "llm-sft-lora",
                    "config": config,
                    "dataset_version_id": version_id,
                    "base_model_id": base,
                    "name": name,
                    "priority": priority,
                    "tokenization_preview_fingerprint": preview["fingerprint"],
                },
            ),
            201,
        )
        return job

    # The first job holds the slot; the next two wait behind it.
    first = start("qa-oncelik-yuva", 100)
    late = start("qa-oncelik-500", 500)
    urgent = start("qa-oncelik-10", 10)
    assert (late["priority"], urgent["priority"]) == (500, 10)
    detail = {
        j["id"]: researcher.ok(researcher.get(f"/v1/training/jobs/{j['id']}"))
        for j in (late, urgent)
    }
    if all(d["status"] == "queued" for d in detail.values()):
        assert detail[urgent["id"]]["queue_position"] < detail[late["id"]]["queue_position"]

    done = {j["id"]: wait_job(researcher, j["id"]) for j in (first, late, urgent)}
    for job in done.values():
        assert job["status"] == "completed", (job["name"], job.get("error_code"))
    started = {key: datetime.fromisoformat(job["started_at"]) for key, job in done.items()}
    assert started[urgent["id"]] < started[late["id"]], (
        "the one with priority 10 started after the one with 500"
    )
