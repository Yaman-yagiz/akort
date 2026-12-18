"""Behaviour of the inference endpoints: engine output, capacity benchmark list and OpenAI proxy.

No engine is started. The session record is written as READY; the proxy connects to
the REAL engine HTTP layer running in the same process (training/inference/openai_http.py,
training/rag_index/serve_pooling.py) with a fake model. The proxy pins the client's
`model` field to the name the session serves, passes the engine's response (usage
counts included) through unchanged, keeps the engine's error code and message; if
the engine is unreachable it returns its own code (502). Generation and reranking
need `inference:use`: a read-only role in the project gets 403.
"""

from __future__ import annotations

import json
import sys
import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_checkpoints_behaviour import _user
from .test_inference import _ready_session
from .test_rag_chat_search import _engine as _pooling_engine
from .test_rag_chat_search import _pooling_session

pytestmark = [pytest.mark.integration, requires_docker]

TRAINING = Path(__file__).resolve().parents[2] / "training"


def _openai_http() -> Any:
    if str(TRAINING) not in sys.path:
        sys.path.insert(0, str(TRAINING))
    from inference import openai_http

    return openai_http


class _CompletionModel:
    """Word = token, context of 32 tokens. Request bodies the engine sees are recorded."""

    name = "motorun-ic-adi"
    max_model_len = 32

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def encode_chat(self, messages: Any) -> list[str]:
        return " ".join(str(m.get("content", "")) for m in messages).split()

    def encode_text(self, text: str) -> list[str]:
        return text.split()

    def prepare(self, body: dict[str, Any], input_ids: list[str]) -> dict[str, Any]:
        self.bodies.append(body)
        if body.get("prompt") == "coktur":
            raise RuntimeError("CUDA out of memory")
        max_tokens = int(body.get("max_tokens", 3))
        if len(input_ids) + max_tokens > self.max_model_len:
            raise _openai_http().RequestError(
                f"Prompt ({len(input_ids)}) + max_tokens ({max_tokens}) exceeds the maximum "
                f"length ({self.max_model_len})."
            )
        return {"prompt": len(input_ids), "max": max_tokens}

    def generate(self, prepared: dict[str, Any], on_text: Any = None) -> tuple[str, int, int, str]:
        words = ["bir", " iki", " uc"][: prepared["max"]]
        for word in words:
            if on_text is not None:
                on_text(word)
        return "".join(words), prepared["prompt"], len(words), "length"


class _NotJson(BaseHTTPRequestHandler):
    """An engine that returns a non-JSON error (e.g. the proxy in front of it while loading)."""

    def log_message(self, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = b"motor yukleniyor"
        self.send_response(503)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Servers:
    def __init__(self) -> None:
        self.servers: list[ThreadingHTTPServer] = []

    def start(self, handler: type[BaseHTTPRequestHandler]) -> int:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.servers.append(server)
        return int(server.server_address[1])

    def close(self) -> None:
        for server in self.servers:
            server.shutdown()
            server.server_close()


@pytest.fixture
def servers(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Servers]:
    from app.core.config import settings

    # The API reaches the engine via `host.docker.internal`; the fake one runs here, on 127.0.0.1.
    monkeypatch.setattr(settings, "inference_host_alias", "127.0.0.1")
    running = _Servers()
    yield running
    running.close()


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"cikarim-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _team(client: Any, admin: dict[str, str]) -> dict[str, Any]:
    """Owner, contributor, project viewer and a researcher who is not a member."""
    team: dict[str, Any] = {}
    for role in ("owner", "contributor", "viewer", "outsider"):
        team[f"{role}_email"], team[role] = await _user(client, admin)
    team["project_id"] = await _project(client, team["owner"])
    for role in ("contributor", "viewer"):
        added = await client.post(
            f"/api/v1/projects/{team['project_id']}/members",
            json={"email": team[f"{role}_email"], "role": role},
            headers=team["owner"],
        )
        assert added.status_code == 201, added.text
    return team


async def _set_session(session_id: Any, **fields: Any) -> None:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    async with session_scope() as session:
        record = await session.get(InferenceSession, uuid.UUID(str(session_id)))
        assert record is not None
        for key, value in fields.items():
            setattr(record, key, value)


async def _stop(*session_ids: Any) -> None:
    """A session left ready would show its memory share and GPU lane as taken."""
    for session_id in session_ids:
        await _set_session(session_id, status="stopped")


def _events(text: str) -> list[Any]:
    events: list[Any] = []
    for line in text.splitlines():
        if line.startswith("data:"):
            data = line[5:].strip()
            events.append(data if data == "[DONE]" else json.loads(data))
    return events


# --- POST /inference/sessions/{id}/v1/completions ----------------------------------


async def test_text_completion_is_relayed_with_the_session_model_and_the_engine_usage(
    client: Any, admin_headers: dict[str, str], servers: _Servers
) -> None:
    team = await _team(client, admin_headers)
    model = _CompletionModel()
    port = servers.start(_openai_http().make_handler(model))
    session_id = await _ready_session(uuid.UUID(team["project_id"]), port)
    url = f"/api/v1/inference/sessions/{session_id}/v1/completions"
    try:
        reply = await client.post(
            url,
            json={"model": "baska-model", "prompt": "merhaba dunya", "max_tokens": 2, "seed": 7},
            headers=team["contributor"],
        )
        assert reply.status_code == 200, reply.text
        body = reply.json()
        assert body["object"] == "text_completion"
        assert body["choices"] == [{"index": 0, "finish_reason": "length", "text": "bir iki"}]
        # Usage counts come from the engine itself; the proxy does not change them.
        assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}
        # Even if the client names another model, the session's model is requested; the rest as is.
        assert model.bodies[-1] == {
            "model": "qwen-test",
            "prompt": "merhaba dunya",
            "max_tokens": 2,
            "seed": 7,
        }

        async with client.stream(
            "POST",
            url,
            json={
                "prompt": "akisli istem",
                "max_tokens": 3,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            headers=team["contributor"],
        ) as stream:
            assert stream.status_code == 200
            assert stream.headers["content-type"].startswith("text/event-stream")
            text = (await stream.aread()).decode()
        events = _events(text)
        assert events[-1] == "[DONE]"
        chunks = [e for e in events[:-1] if e["choices"]]
        assert "".join(e["choices"][0]["text"] for e in chunks) == "bir iki uc"
        assert chunks[-1]["choices"][0]["finish_reason"] == "length"
        usage = [e["usage"] for e in events[:-1] if "usage" in e]
        assert usage == [{"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}]
        assert model.bodies[-1]["model"] == "qwen-test"

        # A request beyond the session's limits never reaches the engine.
        sent = len(model.bodies)
        for payload, code in (
            ({"prompt": "x", "max_tokens": 0}, "inference_bad_max_tokens"),
            ({"prompt": "x", "max_tokens": 4096}, "inference_bad_max_tokens"),
            ({"prompt": "x", "max_tokens": "10"}, "inference_bad_max_tokens"),
            ({"prompt": "x", "n": 5}, "inference_bad_choices"),
        ):
            refused = await client.post(url, json=payload, headers=team["contributor"])
            assert refused.status_code == 422, (payload, refused.text)
            assert refused.json()["code"] == code
        assert len(model.bodies) == sent
    finally:
        await _stop(session_id)


async def test_engine_errors_on_text_completion_keep_their_status_and_message(
    client: Any, admin_headers: dict[str, str], servers: _Servers
) -> None:
    team = await _team(client, admin_headers)
    project_id = uuid.UUID(team["project_id"])
    model = _CompletionModel()
    session_id = await _ready_session(project_id, servers.start(_openai_http().make_handler(model)))
    broken = await _ready_session(project_id, servers.start(_NotJson))
    gone = await _ready_session(project_id, 1)  # nobody is listening
    headers = team["contributor"]

    def url(target: Any) -> str:
        return f"/api/v1/inference/sessions/{target}/v1/completions"

    try:
        overflow = await client.post(
            url(session_id), json={"prompt": "kelime " * 40, "max_tokens": 8}, headers=headers
        )
        assert overflow.status_code == 400
        assert overflow.json()["error"]["type"] == "invalid_request_error"
        assert "exceeds the maximum length (32)" in overflow.json()["error"]["message"]
        empty = await client.post(url(session_id), json={"prompt": ""}, headers=headers)
        assert empty.status_code == 400
        assert empty.json()["error"]["message"] == "prompt must be a non-empty string."
        crashed = await client.post(url(session_id), json={"prompt": "coktur"}, headers=headers)
        assert crashed.status_code == 500
        assert crashed.json()["error"] == {
            "message": "RuntimeError: CUDA out of memory",
            "type": "server_error",
            "code": 500,
        }
        # A non-JSON engine response is wrapped in an OpenAI-shaped error body.
        plain = await client.post(url(broken), json={"prompt": "x"}, headers=headers)
        assert plain.status_code == 503
        assert plain.json() == {"error": {"message": "motor yukleniyor"}}
        down = await client.post(url(gone), json={"prompt": "x"}, headers=headers)
        assert down.status_code == 502 and down.json()["code"] == "inference_unreachable"

        # A broken body is the client's error: 422, it never reaches the engine (it used to be 500).
        sent = len(model.bodies)
        for content in (b'{"prompt": "x"', b"", b'["prompt"]'):
            bad = await client.post(
                url(session_id),
                content=content,
                headers={**headers, "content-type": "application/json"},
            )
            assert bad.status_code == 422, (content, bad.text)
            assert bad.json()["code"] == "invalid_body"
        assert len(model.bodies) == sent

        await _set_session(session_id, status="starting")
        early = await client.post(url(session_id), json={"prompt": "x"}, headers=headers)
        assert early.status_code == 409 and early.json()["code"] == "inference_not_ready"
    finally:
        await _stop(session_id, broken, gone)


async def test_text_completion_is_for_members_who_may_use_sessions(
    client: Any, admin_headers: dict[str, str], servers: _Servers
) -> None:
    team = await _team(client, admin_headers)
    project_id = uuid.UUID(team["project_id"])
    model = _CompletionModel()
    port = servers.start(_openai_http().make_handler(model))
    session_id = await _ready_session(project_id, port)
    pooling = await _pooling_session(project_id, port, mode="embed", base_model_id=None)
    url = f"/api/v1/inference/sessions/{session_id}/v1/completions"
    payload = {"prompt": "merhaba", "max_tokens": 1}
    try:
        viewer = await client.post(url, json=payload, headers=team["viewer"])
        assert viewer.status_code == 403
        assert viewer.json()["code"] == "permission_denied"
        assert viewer.json()["detail"]["permission"] == "inference:use"
        outsider = await client.post(url, json=payload, headers=team["outsider"])
        assert outsider.status_code == 403
        assert model.bodies == []
        owner = await client.post(url, json=payload, headers=team["owner"])
        assert owner.status_code == 200 and owner.json()["choices"][0]["text"] == "bir"

        wrong = await client.post(
            f"/api/v1/inference/sessions/{pooling}/v1/completions",
            json=payload,
            headers=team["owner"],
        )
        assert wrong.status_code == 409 and wrong.json()["code"] == "inference_wrong_engine"
        missing = await client.post(
            f"/api/v1/inference/sessions/{uuid.uuid4()}/v1/completions",
            json=payload,
            headers=team["owner"],
        )
        assert missing.status_code == 404
        assert missing.json()["code"] == "inference_session_not_found"
        assert len(model.bodies) == 1
    finally:
        await _stop(session_id, pooling)


# --- POST /inference/sessions/{id}/v1/rerank ----------------------------------------


def _recording_pooling(mode: str) -> tuple[Any, list[dict[str, Any]]]:
    """Real pooling engine (with a fake model); bodies sent to `rerank` are recorded."""
    module, engine = _pooling_engine(mode)
    original = engine.rerank
    bodies: list[dict[str, Any]] = []

    def rerank(body: dict[str, Any]) -> dict[str, Any]:
        bodies.append(body)
        return original(body)

    engine.rerank = rerank
    return module.make_handler(engine), bodies


async def test_rerank_is_relayed_to_a_reranking_session_with_the_session_model(
    client: Any, admin_headers: dict[str, str], servers: _Servers
) -> None:
    team = await _team(client, admin_headers)
    project_id = uuid.UUID(team["project_id"])
    handler, bodies = _recording_pooling("rerank")
    reranker = await _pooling_session(
        project_id, servers.start(handler), mode="rerank", base_model_id=None
    )
    request = {
        "model": "baska-model",
        "query": "Kanun maddesi",
        "documents": ["birinci metin", "Kanun 5 hukmu", "ucuncu metin"],
        "top_n": 2,
    }
    url = f"/api/v1/inference/sessions/{reranker}/v1/rerank"
    try:
        reply = await client.post(url, json=request, headers=team["contributor"])
        assert reply.status_code == 200, reply.text
        # The fake model ranks the document containing the query's first word on top; top_n applies.
        assert reply.json()["results"] == [
            {"index": 1, "relevance_score": 1.0},
            {"index": 0, "relevance_score": 0.1},
        ]
        assert bodies == [{**request, "model": "bge-rerank"}]

        invalid = await client.post(
            url, json={"query": "x", "documents": "tek metin"}, headers=team["contributor"]
        )
        assert invalid.status_code == 400
        assert invalid.json()["error"]["message"] == "'documents' must be a list of strings."
        not_object = await client.post(url, json=[request], headers=team["contributor"])
        assert not_object.status_code == 422 and not_object.json()["code"] == "invalid_body"

        viewer = await client.post(url, json=request, headers=team["viewer"])
        assert viewer.status_code == 403 and viewer.json()["code"] == "permission_denied"
        outsider = await client.post(url, json=request, headers=team["outsider"])
        assert outsider.status_code == 403
        assert len(bodies) == 2
    finally:
        await _stop(reranker)


async def test_rerank_is_refused_on_a_generation_session_and_by_an_embedding_engine(
    client: Any, admin_headers: dict[str, str], servers: _Servers
) -> None:
    team = await _team(client, admin_headers)
    project_id = uuid.UUID(team["project_id"])
    model = _CompletionModel()
    chat = await _ready_session(project_id, servers.start(_openai_http().make_handler(model)))
    embed_handler, embed_bodies = _recording_pooling("embed")
    embedder = await _pooling_session(
        project_id, servers.start(embed_handler), mode="embed", base_model_id=None
    )
    gone = await _pooling_session(project_id, 1, mode="rerank", base_model_id=None)
    request = {"query": "Kanun", "documents": ["Kanun 1"]}
    headers = team["contributor"]
    try:
        wrong = await client.post(
            f"/api/v1/inference/sessions/{chat}/v1/rerank", json=request, headers=headers
        )
        assert wrong.status_code == 409
        assert wrong.json()["code"] == "inference_wrong_engine"
        assert wrong.json()["detail"] == {"engine": "transformers"}
        assert model.bodies == []
        # A pooling session in embedding mode forwards the request; the engine refuses it.
        embedding = await client.post(
            f"/api/v1/inference/sessions/{embedder}/v1/rerank", json=request, headers=headers
        )
        assert embedding.status_code == 400
        assert embedding.json()["error"]["message"] == (
            "This session serves an embedding model; use /v1/embeddings."
        )
        assert embed_bodies == [{**request, "model": "bge-embed"}]
        down = await client.post(
            f"/api/v1/inference/sessions/{gone}/v1/rerank", json=request, headers=headers
        )
        assert down.status_code == 502 and down.json()["code"] == "inference_unreachable"
        await _set_session(embedder, status="stopping")
        closing = await client.post(
            f"/api/v1/inference/sessions/{embedder}/v1/rerank", json=request, headers=headers
        )
        assert closing.status_code == 409 and closing.json()["code"] == "inference_not_ready"
    finally:
        await _stop(chat, embedder, gone)


# --- GET /inference/sessions/{id}/logs ----------------------------------------------


async def test_session_logs_show_the_engine_output_to_members_only(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    project_id = uuid.UUID(team["project_id"])
    failed = await _ready_session(project_id, 1, name="coken oturum")
    tail = "[serve] Loading the model\n[serve] Error: CUDA out of memory"
    await _set_session(failed, status="failed", log_tail=tail)
    quiet = await _ready_session(project_id, 1, name="sessiz oturum")
    await _set_session(quiet, status="stopped", log_tail=None)

    response = await client.get(f"/api/v1/inference/sessions/{failed}/logs", headers=team["viewer"])
    assert response.status_code == 200, response.text
    assert response.json() == {"session_id": str(failed), "status": "failed", "log_tail": tail}
    # Without output: empty text (not None).
    empty = await client.get(f"/api/v1/inference/sessions/{quiet}/logs", headers=team["owner"])
    assert empty.json() == {"session_id": str(quiet), "status": "stopped", "log_tail": ""}

    outsider = await client.get(
        f"/api/v1/inference/sessions/{failed}/logs", headers=team["outsider"]
    )
    assert outsider.status_code == 403
    assert "CUDA" not in outsider.text
    missing = await client.get(
        f"/api/v1/inference/sessions/{uuid.uuid4()}/logs", headers=team["owner"]
    )
    assert missing.status_code == 404
    assert missing.json()["code"] == "inference_session_not_found"


# --- GET /inference/benchmarks ------------------------------------------------------


async def _benchmark(
    project_id: str, session_id: Any, *, created_at: datetime, concurrency: list[int]
) -> str:
    from app.db.session import session_scope
    from app.models.inference import InferenceBenchmark

    async with session_scope() as session:
        row = InferenceBenchmark(
            project_id=uuid.UUID(project_id),
            session_id=uuid.UUID(str(session_id)),
            session_snapshot_json={"session_id": str(session_id), "served_model_name": "qwen"},
            config_json={"concurrency_levels": concurrency},
            status="completed",
            results_json={"levels": [{"concurrency": c} for c in concurrency]},
            created_at=created_at,
        )
        session.add(row)
        await session.flush()
        return str(row.id)


async def test_benchmarks_are_listed_per_project_newest_first_and_outlive_their_session(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    project_id = team["project_id"]
    first_session = await _ready_session(uuid.UUID(project_id), 1, name="birinci")
    second_session = await _ready_session(uuid.UUID(project_id), 1, name="ikinci")
    await _stop(first_session, second_session)
    start = datetime(2026, 3, 1, tzinfo=UTC)
    oldest = await _benchmark(project_id, first_session, created_at=start, concurrency=[1])
    middle = await _benchmark(
        project_id, second_session, created_at=start + timedelta(minutes=1), concurrency=[1, 4]
    )
    newest = await _benchmark(
        project_id, first_session, created_at=start + timedelta(minutes=2), concurrency=[8]
    )
    foreign_project = await _project(client, admin_headers)
    foreign_session = await _ready_session(uuid.UUID(foreign_project), 1)
    await _stop(foreign_session)
    foreign = await _benchmark(foreign_project, foreign_session, created_at=start, concurrency=[1])
    url = "/api/v1/inference/benchmarks"

    async def ids(headers: dict[str, str], **params: Any) -> list[str]:
        response = await client.get(
            url, params={"project_id": project_id, **params}, headers=headers
        )
        assert response.status_code == 200, response.text
        return [row["id"] for row in response.json()]

    assert await ids(team["viewer"]) == [newest, middle, oldest]
    assert await ids(team["owner"], session_id=str(first_session)) == [newest, oldest]
    assert await ids(team["owner"], limit=1) == [newest]
    # Filtering by another project's session does not bring that project's benchmarks.
    assert await ids(team["owner"], session_id=str(foreign_session)) == []
    rows = (await client.get(url, params={"project_id": project_id}, headers=team["owner"])).json()
    assert rows[0]["config_json"] == {"concurrency_levels": [8]}
    assert rows[0]["results_json"] == {"levels": [{"concurrency": 8}]}
    assert foreign not in {row["id"] for row in rows}

    # When the session is deleted the benchmark stays; its session id is cleared, snapshot kept.
    deleted = await client.request(
        "DELETE",
        f"/api/v1/inference/sessions/{second_session}",
        json={"confirm_name": "ikinci"},
        headers=team["owner"],
    )
    assert deleted.status_code == 200, deleted.text
    after = (await client.get(url, params={"project_id": project_id}, headers=team["owner"])).json()
    kept = next(row for row in after if row["id"] == middle)
    assert kept["session_id"] is None
    assert kept["session_snapshot_json"]["session_id"] == str(second_session)

    outsider = await client.get(url, params={"project_id": project_id}, headers=team["outsider"])
    assert outsider.status_code == 403
    assert newest not in outsider.text
    assert (await client.get(url, headers=team["owner"])).status_code == 422
