"""The judge in an inference session: selection rules, spec, fingerprint, HTTP completer.

Why: the judge was only loaded in bf16 with transformers inside the evaluation container.
The models best suited to Spark (Qwen3.6-35B NVFP4) could not be judges, and a 32B bf16 judge
was reloaded (65 GB) for every evaluation (2026-10-14, 60 samples 10-26 min).
"""

from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from .test_inference import _base_model_id, _ready_session

REPO = Path(__file__).resolve().parents[2]
RUBRIC = [{"key": "dogruluk", "description": "Dogru mu?"}]


async def _judge_session(
    project_id: uuid.UUID, key: str, *, port: int, status: str = "ready"
) -> uuid.UUID:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    session_id = await _ready_session(project_id, port, name=f"yargic {key}", engine="vllm")
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        record.base_model_id = await _base_model_id(key)
        record.status = status
    return session_id


async def _suite(client: Any, headers: dict[str, str], project_id: uuid.UUID, judge: Any) -> str:
    from .test_evaluation_split import _dataset_version

    version_id = await _dataset_version(
        project_id, {"train": 8, "validation": 2, "test": 2}, task_type="llm-sft"
    )
    metric_config: dict[str, Any] = {"split": "validation"}
    if judge is not None:
        metric_config["judge"] = judge
    response = await client.post(
        "/api/v1/evaluation-suites",
        json={
            "project_id": str(project_id),
            "name": f"yargic-oturumu-{uuid.uuid4().hex[:4]}",
            "task_type": "llm-sft",
            "dataset_version_id": str(version_id),
            "metric_config": metric_config,
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


@pytest.fixture
def no_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.api.v1 import evaluations as evaluations_api
    from app.core.config import settings

    monkeypatch.setattr(settings, "compute_provider", "local-process")

    async def fake_enqueue(*args: Any, **kwargs: Any) -> str:
        return "test"

    monkeypatch.setattr(evaluations_api, "enqueue", fake_enqueue)


async def test_a_judge_session_runs_the_suite_judge_and_changes_its_identity(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], no_queue: None
) -> None:
    from app.db.session import session_scope
    from app.models.evaluation import EvaluationRun
    from app.services import judge as judge_service
    from app.workers.evaluation_runner import _build_spec

    project = seeded["project_id"]
    judge_id = await _base_model_id("qwen3.6-35b-a3b-nvfp4")
    suite_id = await _suite(
        client,
        researcher_headers,
        project,
        {"enabled": True, "base_model_id": str(judge_id), "rubric": RUBRIC},
    )
    target = await _ready_session(project, 45111, name="olculen")

    async def start(**extra: Any) -> Any:
        return await client.post(
            "/api/v1/evaluation-runs",
            json={"suite_id": suite_id, "inference_session_id": str(target), **extra},
            headers=researcher_headers,
        )

    # Transformers cannot load NVFP4: a run without a session would fail in the container.
    refused = await start()
    assert refused.status_code == 422 and refused.json()["code"] == "judge_session_required"

    wrong_model = await _judge_session(project, "qwen2.5-0.5b-instruct", port=45112)
    mismatch = await start(judge_session_id=str(wrong_model))
    assert mismatch.status_code == 422
    assert mismatch.json()["code"] == "judge_session_model_mismatch"

    loading = await _judge_session(project, "qwen3.6-35b-a3b-nvfp4", port=45113, status="loading")
    not_ready = await start(judge_session_id=str(loading))
    assert not_ready.status_code == 409 and not_ready.json()["code"] == "inference_not_ready"

    itself = await start(judge_session_id=str(target))
    assert itself.status_code == 422 and itself.json()["code"] == "judge_session_is_target"

    judge_session = await _judge_session(project, "qwen3.6-35b-a3b-nvfp4", port=45114)
    created = await start(judge_session_id=str(judge_session))
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["target_json"]["judge_session"]["session_id"] == str(judge_session)
    assert body["target_json"]["judge_session"]["engine"] == "vllm"

    async with session_scope() as session:
        run = await session.get(EvaluationRun, uuid.UUID(body["id"]))
        assert run is not None
        spec = await _build_spec(session, run)
    judge = spec["judge"]
    assert judge["endpoint"] == {"base_url": "http://127.0.0.1:45114", "model": "qwen-test"}
    assert judge["concurrency"] >= 1
    assert judge["runtime"]["kind"] == "inference_session"
    # Same model, same rubric: the judge in a session is not the same identity as the one in
    # a container.
    local = judge_service.resolve(
        {"judge": {"enabled": True, "rubric": RUBRIC}}, model_ref=judge["model_ref"]
    )
    assert local is not None and local["fingerprint"] != judge["fingerprint"]


async def test_a_judge_session_needs_an_enabled_judge(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], no_queue: None
) -> None:
    project = seeded["project_id"]
    suite_id = await _suite(client, researcher_headers, project, None)
    target = await _ready_session(project, 45121, name="olculen")
    judge_session = await _judge_session(project, "qwen2.5-0.5b-instruct", port=45122)
    response = await client.post(
        "/api/v1/evaluation-runs",
        json={
            "suite_id": suite_id,
            "inference_session_id": str(target),
            "judge_session_id": str(judge_session),
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "judge_session_without_judge"


def test_the_container_judge_keeps_its_old_fingerprint() -> None:
    """Without a session field the fingerprint does not change: past scores stay comparable."""
    from app.services import judge as judge_service

    config = {"judge": {"enabled": True, "rubric": RUBRIC}}
    plain = judge_service.resolve(config, model_ref="m")
    assert plain is not None and "runtime" not in plain
    with_runtime = judge_service.resolve(
        config, model_ref="m", runtime={"engine": "vllm", "quantization": None}
    )
    assert with_runtime is not None
    assert with_runtime["fingerprint"] != plain["fingerprint"]
    payload = {
        "model_ref": "m",
        "rubric": plain["rubric"],
        "scale": plain["scale"],
        "prompt_template": plain["prompt_template"],
    }
    import hashlib

    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert plain["fingerprint"] == hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _session_completer(sleep: Any = None) -> Any:
    import time
    import types

    clock = types.SimpleNamespace(sleep=sleep) if sleep else time
    source = (REPO / "training/evaluation/evaluate.py").read_text(encoding="utf-8")
    start = source.index("# Retry count of the scoring request sent to the session")
    end = source.index("\ndef ", source.index("def _session_completer") + 10)
    namespace: dict[str, Any] = {"Any": Any, "time": clock, "Reporter": object}
    exec(compile(source[start:end], "evaluate.py", "exec"), namespace)  # noqa: S102
    return namespace["_session_completer"]


def test_the_session_judge_scores_in_parallel_in_order_and_without_thinking() -> None:
    seen: list[dict[str, Any]] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                seen.append(body)
            if "chat_template_kwargs" in body:
                # An engine that does not know the field: the client must retry without it.
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "unknown field chat_template_kwargs"}')
                return
            text = body["messages"][0]["content"]
            reply = {"choices": [{"message": {"content": f"puan {text[-1]}"}}]}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        complete = _session_completer()(
            {"base_url": f"http://127.0.0.1:{server.server_port}", "model": "yargic"}, 4, None
        )
        texts = [f"istem {i}" for i in range(9)]
        assert complete(texts, 8) == [f"puan {i}" for i in range(9)]
    finally:
        server.shutdown()
    first = seen[0]
    assert first["temperature"] == 0 and first["max_tokens"] == 8
    assert first["chat_template_kwargs"] == {"enable_thinking": False}
    # Every prompt was finally answered without the field; once rejected, the field is not
    # sent again.
    answered = [body for body in seen if "chat_template_kwargs" not in body]
    assert len(answered) == len(texts)
    assert len(seen) - len(answered) <= 4


def test_an_unreachable_judge_session_stops_the_evaluation() -> None:
    """If the session closed, the judge does not silently count it as 'unreadable'."""
    complete = _session_completer(sleep=lambda _seconds: None)(
        {"base_url": "http://127.0.0.1:9", "model": "yargic"}, 2, None
    )
    with pytest.raises(RuntimeError, match="The judge session did not answer"):
        complete(["istem"], 8)
