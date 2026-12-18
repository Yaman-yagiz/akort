"""Behaviour of the run endpoints: detail, evidence, live stream, chaining candidates, preview.

Run detail and evidence are built from the recorded fields; the tests check that
these fields are derived correctly in the response (primary metric, the gap between
the VRAM estimate and the measured peak) and that another project's run is not
visible. The live stream connects to the app itself over ASGI; the first event
published with `events.publish` is read. The tokenization preview does not go
outside: the base model's tokenizer is a small tokenizer built in a temporary dir.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_registry import _make_real_run
from .test_api_training import ROWS, _ready_dataset

pytestmark = [pytest.mark.integration, requires_docker]


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"kosu-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _update_run(run_id: str, **fields: Any) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingRun

    async with session_scope() as session:
        run = await session.get(TrainingRun, uuid.UUID(run_id))
        assert run is not None
        for key, value in fields.items():
            setattr(run, key, value)


async def _update_job_of(run_id: str, **fields: Any) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        run = await session.get(TrainingRun, uuid.UUID(run_id))
        assert run is not None
        job = await session.get(TrainingJob, run.job_id)
        assert job is not None
        for key, value in fields.items():
            setattr(job, key, value)


# --- GET /runs/{id} ---------------------------------------------------------------


async def test_run_detail_carries_its_recorded_fields_and_derived_primary_metric(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    metrics = {"eval/f1_macro": 0.81, "eval/loss": 0.42, "train/loss": 0.3}
    run = await _make_real_run(seeded["project_id"], metrics)
    await _update_run(run["run_id"], peak_vram_mb=5100, current_step=250, total_steps=250)

    response = await client.get(f"/api/v1/runs/{run['run_id']}", headers=researcher_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["id"] == run["run_id"]
    assert body["project_id"] == str(seeded["project_id"])
    assert body["seed"] == 42
    assert body["is_mock"] is False
    assert body["final_metrics_json"] == metrics
    assert body["peak_vram_mb"] == 5100
    assert (body["current_step"], body["total_steps"]) == (250, 250)
    assert body["duration_seconds"] == 120
    # The classification template's primary metric is F1, not loss.
    assert body["primary_metric"] == {
        "key": "eval/f1_macro",
        "value": 0.81,
        "lower_is_better": False,
    }
    assert body["resource_usage"]["duration_seconds"] == 120

    # If the user chose `metric_for_best_model`, that is the primary metric.
    await _update_job_of(run["run_id"], config_json={"metric_for_best_model": "eval_loss"})
    chosen = (await client.get(f"/api/v1/runs/{run['run_id']}", headers=researcher_headers)).json()
    assert chosen["primary_metric"] == {
        "key": "eval/loss",
        "value": 0.42,
        "lower_is_better": True,
    }


async def test_a_run_of_a_foreign_project_is_not_shown(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    project_id = await _project(client, admin_headers)
    run = await _make_real_run(uuid.UUID(project_id), {"eval/f1_macro": 0.5})

    denied = await client.get(f"/api/v1/runs/{run['run_id']}", headers=researcher_headers)
    assert denied.status_code == 403
    assert "final_metrics_json" not in denied.json()
    assert (
        await client.get(f"/api/v1/runs/{run['run_id']}", headers=admin_headers)
    ).status_code == 200
    missing = await client.get(f"/api/v1/runs/{uuid.uuid4()}", headers=researcher_headers)
    assert missing.status_code == 404


# --- GET /runs/{id}/evidence -------------------------------------------------------


REPRO = {
    "environment": {"image_digest": "sha256:abc", "verdict": "reproducible"},
    "git": {"commit": "033e678", "dirty": False},
    "library_versions": {"transformers": "5.17.0", "peft": "0.17.1"},
    "dataset": {"version_id": "v1", "content_hash": "deadbeef"},
}


async def test_run_evidence_sets_the_vram_estimate_beside_the_measured_peak(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    await _update_run(run["run_id"], repro_json=REPRO, peak_vram_mb=5000, peak_host_ram_mb=9000)
    await _update_job_of(
        run["run_id"],
        config_json={
            "quantization": "4bit-nf4",
            "max_seq_length": 1024,
            "per_device_batch_size": 2,
            "gradient_checkpointing": True,
        },
        vram_estimate_json={
            "total_mb": 4000,
            "capacity_mb": 8000,
            "method": "analytic",
            "zone": "green",
        },
    )

    response = await client.get(
        f"/api/v1/runs/{run['run_id']}/evidence", headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["run_id"] == run["run_id"]
    assert body["environment"] == REPRO["environment"]
    assert body["git"] == REPRO["git"]
    assert body["library_versions"] == REPRO["library_versions"]
    assert body["dataset"] == REPRO["dataset"]
    calibration = body["vram_calibration"]
    assert calibration["estimated_mb"] == 4000
    assert calibration["measured_peak_mb"] == 5000
    assert calibration["measured"] is True
    # Measured is 25% above the estimate: it was optimistic and the tolerance (20%) was exceeded.
    assert calibration["error_ratio"] == 0.25
    assert calibration["error_mb"] == 1000
    assert calibration["direction"] == "under"
    assert calibration["within_tolerance"] is False
    assert calibration["measured_utilization"] == 0.625
    assert calibration["conditions"] == {
        "quantization": "4bit-nf4",
        "optim": None,
        "gradient_checkpointing": True,
        "seq_len": 1024,
        "batch_size": 2,
    }
    assert calibration["host_ram"]["measured_peak_mb"] == 9000


async def test_run_evidence_does_not_invent_a_deviation_when_a_number_is_missing(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    no_estimate = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    await _update_run(no_estimate["run_id"], peak_vram_mb=5000)
    body = (
        await client.get(
            f"/api/v1/runs/{no_estimate['run_id']}/evidence", headers=researcher_headers
        )
    ).json()
    assert body["environment"] is None
    assert body["library_versions"] == {}
    assert body["vram_calibration"]["measured"] is False
    assert "error_ratio" not in body["vram_calibration"]
    assert body["vram_calibration"]["reason"].startswith("No estimate")

    no_peak = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    await _update_job_of(no_peak["run_id"], vram_estimate_json={"total_mb": 4000})
    calibration = (
        await client.get(f"/api/v1/runs/{no_peak['run_id']}/evidence", headers=researcher_headers)
    ).json()["vram_calibration"]
    assert calibration["estimated_mb"] == 4000
    assert calibration["measured"] is False
    assert calibration["reason"].startswith("Peak VRAM could not be measured")


async def test_run_evidence_of_a_foreign_project_is_refused(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    project_id = await _project(client, admin_headers)
    run = await _make_real_run(uuid.UUID(project_id), {"eval/f1_macro": 0.5})
    await _update_run(run["run_id"], repro_json=REPRO)
    denied = await client.get(f"/api/v1/runs/{run['run_id']}/evidence", headers=researcher_headers)
    assert denied.status_code == 403
    assert "sha256:abc" not in denied.text


# --- GET /runs/{id}/stream ---------------------------------------------------------


def _sse_events(buffer: bytes) -> list[dict[str, str]]:
    """Completed SSE events (`event:` / `data:` lines)."""
    text = buffer.decode("utf-8").replace("\r\n", "\n")
    events = []
    for block in text.split("\n\n")[:-1]:
        fields: dict[str, str] = {}
        for line in block.split("\n"):
            if line.startswith(":") or ":" not in line:
                continue
            name, _, value = line.partition(":")
            fields[name] = value.lstrip(" ")
        if fields:
            events.append(fields)
    return events


class _AsgiStream:
    """A client that connects to the app directly over ASGI (behaves like uvicorn).

    `httpx.ASGITransport` buffers the response until the app finishes; since the SSE
    stream never finishes it cannot be read with it. This driver yields the response
    parts as they arrive and sends `http.disconnect` when closed.
    """

    def __init__(self, app: Any, path: str, query: str) -> None:
        self.app = app
        self.scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": query.encode(),
            "root_path": "",
            "headers": [(b"host", b"test"), (b"accept", b"text/event-stream")],
            "client": ("127.0.0.1", 50000),
            "server": ("test", 80),
        }
        self.messages: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.disconnected = asyncio.Event()
        self.request_sent = False
        self.task: asyncio.Task[None] | None = None

    async def _receive(self) -> dict[str, Any]:
        if not self.request_sent:
            self.request_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await self.disconnected.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message: dict[str, Any]) -> None:
        await self.messages.put(message)

    async def __aenter__(self) -> _AsgiStream:
        self.task = asyncio.create_task(self.app(self.scope, self._receive, self._send))
        return self

    async def start(self) -> tuple[int, dict[str, str]]:
        message = await asyncio.wait_for(self.messages.get(), timeout=15)
        assert message["type"] == "http.response.start", message
        headers = {key.decode(): value.decode() for key, value in message["headers"]}
        return int(message["status"]), headers

    async def body(self) -> bytes:
        chunks = []
        while True:
            message = await asyncio.wait_for(self.messages.get(), timeout=15)
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                return b"".join(chunks)

    async def first_event(self, *, skip: str = "ping") -> dict[str, str]:
        buffer = b""
        while True:
            message = await asyncio.wait_for(self.messages.get(), timeout=15)
            assert message["type"] == "http.response.body", message
            buffer += message.get("body", b"")
            for event in _sse_events(buffer):
                if event.get("event") != skip:
                    return event

    async def __aexit__(self, *exc: object) -> None:
        self.disconnected.set()
        assert self.task is not None
        await asyncio.wait_for(self.task, timeout=15)


async def test_the_run_stream_delivers_the_runs_published_events_with_a_ticket(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import events
    from app.services.queue import run_channel
    from sse_starlette.sse import AppStatus

    # sse_starlette's shutdown event binds to the first event loop that waits on it; live
    # server tests may wait in another loop. This test uses its own event.
    monkeypatch.setattr(AppStatus, "should_exit_event", None)
    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    other = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.7})
    path = f"/v1/runs/{run['run_id']}/stream"
    ticket = (
        await client.post("/api/v1/stream-tickets", json={"path": path}, headers=researcher_headers)
    ).json()["ticket"]

    async def publisher() -> None:
        # The subscription is set up when the stream starts; anything published before is lost.
        for sequence in range(100):
            await events.publish(
                run_channel(other["run_id"]), {"type": "progress", "step": 999, "run": "baska"}
            )
            await events.publish(
                run_channel(run["run_id"]),
                {"type": "progress", "step": 7, "run_id": run["run_id"], "sequence": sequence},
            )
            await asyncio.sleep(0.1)

    app = client._transport.app
    async with _AsgiStream(app, f"/api{path}", f"ticket={ticket}") as stream:
        status, headers = await stream.start()
        assert status == 200
        assert headers["content-type"].startswith("text/event-stream")
        sender = asyncio.create_task(publisher())
        try:
            event = await stream.first_event()
        finally:
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sender
    assert event["event"] == "progress"
    data = json.loads(event["data"])
    assert data["run_id"] == run["run_id"]
    assert data["step"] == 7
    assert "baska" not in event["data"]

    # A ticket is single-use: the same ticket does not open a stream a second time.
    async with _AsgiStream(app, f"/api{path}", f"ticket={ticket}") as again:
        status, _ = await again.start()
        assert status == 401
        assert json.loads(await again.body())["code"] == "stream_ticket_invalid"


async def test_the_run_stream_of_a_foreign_project_is_refused(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    project_id = await _project(client, admin_headers)
    run = await _make_real_run(uuid.UUID(project_id), {"eval/f1_macro": 0.5})
    # A request with a header is also checked in the run's project (before the stream opens).
    denied = await client.get(f"/api/v1/runs/{run['run_id']}/stream", headers=researcher_headers)
    assert denied.status_code == 403
    ticket = await client.post(
        "/api/v1/stream-tickets",
        json={"path": f"/v1/runs/{run['run_id']}/stream"},
        headers=researcher_headers,
    )
    assert ticket.status_code == 403


# --- GET /training/init-from-candidates --------------------------------------------


async def _version_for(
    project_id: str,
    *,
    template_key: str,
    base_model_id: uuid.UUID | None,
    mock: bool = False,
    checkpoint_deleted: bool = False,
) -> dict[str, Any]:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.model import ModelVersion
    from app.models.outputs import Checkpoint

    task_type = "text-classification" if template_key == "text-classification" else "llm-sft"
    made = await _make_real_run(
        uuid.UUID(project_id),
        {"eval/loss": 1.0},
        template_key=template_key,
        task_type=task_type,
    )
    await _update_job_of(made["run_id"], base_model_id=base_model_id)
    async with session_scope() as session:
        version = await session.get(ModelVersion, uuid.UUID(made["version_id"]))
        assert version is not None
        version.is_mock = mock
        if checkpoint_deleted:
            checkpoint = await session.get(Checkpoint, uuid.UUID(made["checkpoint_id"]))
            assert checkpoint is not None
            checkpoint.deleted_at = utcnow()
    return made


async def _base_model_ids() -> tuple[uuid.UUID, uuid.UUID]:
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as session:
        rows = list(
            (
                await session.execute(
                    select(BaseModelCatalog.id)
                    .where(BaseModelCatalog.family == "qwen2")
                    .order_by(BaseModelCatalog.key)
                    .limit(2)
                )
            ).scalars()
        )
    assert len(rows) == 2
    return rows[0], rows[1]


async def test_only_chainable_live_versions_of_the_project_are_offered(
    client: Any, researcher_headers: dict[str, str], viewer_headers: dict[str, str]
) -> None:
    project_id = await _project(client, researcher_headers)
    base_a, base_b = await _base_model_ids()
    sft_a = await _version_for(project_id, template_key="llm-sft-lora", base_model_id=base_a)
    orpo_a = await _version_for(project_id, template_key="llm-orpo-lora", base_model_id=base_a)
    sft_b = await _version_for(project_id, template_key="llm-sft-lora", base_model_id=base_b)
    # To be filtered out: classification template, mock version, deleted checkpoint.
    await _version_for(project_id, template_key="text-classification", base_model_id=base_a)
    await _version_for(project_id, template_key="llm-sft-lora", base_model_id=base_a, mock=True)
    await _version_for(
        project_id, template_key="llm-sft-lora", base_model_id=base_a, checkpoint_deleted=True
    )
    # Another project's version is filtered out too.
    other_project = await _project(client, researcher_headers)
    await _version_for(other_project, template_key="llm-sft-lora", base_model_id=base_a)

    params = {"project_id": project_id, "template_key": "llm-orpo-lora"}
    response = await client.get(
        "/api/v1/training/init-from-candidates", params=params, headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    rows = response.json()
    # Newest first.
    assert [row["id"] for row in rows] == [
        sft_b["version_id"],
        orpo_a["version_id"],
        sft_a["version_id"],
    ]
    first = rows[0]
    assert first["version_no"] == 1
    assert first["source_template_key"] == "llm-sft-lora"
    assert first["status"] == "draft"
    assert first["model_name"].startswith("registry-model-")

    # Same base model: an adapter does not sit on top of another architecture.
    same_base = await client.get(
        "/api/v1/training/init-from-candidates",
        params={**params, "base_model_id": str(base_a)},
        headers=researcher_headers,
    )
    assert [row["id"] for row in same_base.json()] == [
        orpo_a["version_id"],
        sft_a["version_id"],
    ]

    # A target template that cannot be chained has no candidates.
    classification = await client.get(
        "/api/v1/training/init-from-candidates",
        params={**params, "template_key": "text-classification"},
        headers=researcher_headers,
    )
    assert classification.status_code == 200
    assert classification.json() == []
    unknown = await client.get(
        "/api/v1/training/init-from-candidates",
        params={**params, "template_key": "yok-boyle-sablon"},
        headers=researcher_headers,
    )
    assert unknown.status_code == 404
    # A non-member cannot see the candidates.
    outsider = await client.get(
        "/api/v1/training/init-from-candidates", params=params, headers=viewer_headers
    )
    assert outsider.status_code == 403


# --- POST /training/tokenization-preview -------------------------------------------


def _tiny_tokenizer(directory: Path) -> Path:
    """A small tokenizer that needs no network: word level, with a chat template."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "<unk>", "<eos>", "<user>", "<assistant>"]
    for row in ROWS:
        for text in (row["instruction"], row["output"]):
            words.extend(text.split())
    vocab: dict[str, int] = {}
    for word in words:
        vocab.setdefault(word, len(vocab))
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}<{{ m['role'] }}> {{ m['content'] }} <eos> {% endfor %}"
        "{% if add_generation_prompt %}<assistant> {% endif %}"
    )
    tokenizer.save_pretrained(directory)
    return directory


async def _local_base_model(tokenizer_dir: Path) -> uuid.UUID:
    """A row with the small catalog Qwen's architecture and its tokenizer in a local dir."""
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    suffix = uuid.uuid4().hex[:8]
    async with session_scope() as session:
        source = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.key == "qwen2.5-0.5b-instruct")
            )
        ).scalar_one()
        skipped = {"id", "key", "display_name", "hf_id", "local_path", "created_at", "updated_at"}
        values = {
            column.key: getattr(source, column.key)
            for column in BaseModelCatalog.__table__.columns
            if column.key not in skipped
        }
        row = BaseModelCatalog(
            **values,
            key=f"tiny-tok-{suffix}",
            display_name=f"Tiny tokenizer {suffix}",
            hf_id=f"akort-test/tiny-tok-{suffix}",
            local_path=str(tokenizer_dir),
        )
        session.add(row)
        await session.flush()
        return row.id


async def test_tokenization_preview_renders_rows_masks_the_prompt_and_binds_job_creation(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], tmp_path: Path
) -> None:
    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    base_model_id = await _local_base_model(_tiny_tokenizer(tmp_path / "tokenizer"))
    config = {"max_seq_length": 512, "num_epochs": 1}
    request = {
        "template_key": "llm-sft-lora",
        "config": config,
        "dataset_version_id": version_id,
        "base_model_id": str(base_model_id),
        "sample_count": 2,
    }

    response = await client.post(
        "/api/v1/training/tokenization-preview", json=request, headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["max_seq_length"] == 512
    assert preview["eos_token"] == "<eos>"
    assert preview["train_on_completions_only"] is True
    assert len(preview["samples"]) == 2
    for sample in preview["samples"]:
        user, assistant = sample["messages"]
        assert user["role"] == "user"
        assert user["content"].startswith("Ornek talimat")
        assert assistant["role"] == "assistant"
        # Only answer tokens (and the end token) go into the loss; the prompt is masked.
        in_loss = [token["text"] for token in sample["tokens"] if token["in_loss"]]
        assert in_loss == [*assistant["content"].split(), "<eos>"]
        masked = [token["text"] for token in sample["tokens"] if not token["in_loss"]]
        assert masked[:2] == ["<user>", "Ornek"]
        assert sample["loss_token_count"] == len(in_loss)
        assert sample["token_count"] == len(sample["tokens"])
        assert sample["truncated"] is False
        # The tokenizer knows every word of the rows: no unknown tokens.
        assert all(token["text"] != "<unk>" for token in sample["tokens"])
    assert len(preview["fingerprint"]) == 64

    job_body = {
        "project_id": project_id,
        "name": f"onizlemeli-{uuid.uuid4().hex[:6]}",
        "template_key": "llm-sft-lora",
        "config": config,
        "dataset_version_id": version_id,
        "base_model_id": str(base_model_id),
    }
    # A render setting (system prompt) changed after the preview invalidates the consent.
    changed = await client.post(
        "/api/v1/training/jobs",
        json={
            **job_body,
            "config": {**config, "system_prompt": "Kisa cevap ver."},
            "tokenization_preview_fingerprint": preview["fingerprint"],
        },
        headers=researcher_headers,
    )
    assert changed.status_code == 409, changed.text
    assert changed.json()["code"] == "tokenization_preview_invalid"

    created = await client.post(
        "/api/v1/training/jobs",
        json={**job_body, "tokenization_preview_fingerprint": preview["fingerprint"]},
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    cancelled = await client.post(
        f"/api/v1/training/jobs/{created.json()['id']}/cancel",
        json={"reason": "test isi; kuyrukta kalmasin"},
        headers=researcher_headers,
    )
    assert cancelled.status_code == 200, cancelled.text


async def test_tokenization_preview_is_limited_to_writers_of_the_datasets_project(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    seeded: dict[str, Any],
    tmp_path: Path,
) -> None:
    foreign_project = await _project(client, admin_headers)
    foreign_version = await _ready_dataset(client, admin_headers, foreign_project)
    own_version = await _ready_dataset(client, researcher_headers, str(seeded["project_id"]))
    base_model_id = await _local_base_model(_tiny_tokenizer(tmp_path / "tokenizer"))
    request = {
        "template_key": "llm-sft-lora",
        "config": {"max_seq_length": 512},
        "base_model_id": str(base_model_id),
    }

    outsider = await client.post(
        "/api/v1/training/tokenization-preview",
        json={**request, "dataset_version_id": foreign_version},
        headers=researcher_headers,
    )
    assert outsider.status_code == 403
    viewer = await client.post(
        "/api/v1/training/tokenization-preview",
        json={**request, "dataset_version_id": own_version},
        headers=viewer_headers,
    )
    assert viewer.status_code == 403
    not_applicable = await client.post(
        "/api/v1/training/tokenization-preview",
        json={**request, "template_key": "text-classification", "dataset_version_id": own_version},
        headers=researcher_headers,
    )
    assert not_applicable.status_code == 422
    assert not_applicable.json()["code"] == "preview_not_applicable"
