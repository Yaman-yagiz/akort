"""OpenAI-compatible HTTP layer of the transformers engine (with a fake engine, no torch).

Found in a live browser test: in a streaming request the 200 header was written
before validation. A context overflow reached the client as 200 + an empty stream,
the chat screen never showed the error, and the overflowing message stayed in the
history and silently broke every following message too.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

TRAINING = Path(__file__).resolve().parents[2] / "training"
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

from inference.openai_http import RequestError, make_handler  # noqa: E402


class FakeEngine:
    """Word = token. Context is 32 tokens."""

    name = "sahte-model"
    max_model_len = 32

    def encode_chat(self, messages: Any) -> list[str]:
        if not isinstance(messages, list) or not messages:
            raise RequestError("messages must be a non-empty list.")
        return " ".join(str(m.get("content", "")) for m in messages).split()

    def encode_text(self, text: str) -> list[str]:
        return text.split()

    def prepare(self, body: dict[str, Any], input_ids: list[str]) -> dict[str, Any]:
        max_tokens = int(body.get("max_tokens", 4))
        if len(input_ids) + max_tokens > self.max_model_len:
            raise RequestError(
                f"Prompt ({len(input_ids)}) + max_tokens ({max_tokens}) exceeds the maximum "
                f"length ({self.max_model_len})."
            )
        return {"prompt": len(input_ids), "fail": body.get("fail")}

    def generate(self, prepared: dict[str, Any], on_text: Any = None) -> tuple[str, int, int, str]:
        pieces = ["Merhaba", " dunya"]
        for index, piece in enumerate(pieces):
            if on_text is not None:
                on_text(piece)
            if prepared["fail"] == "mid" and index == 0:
                raise RuntimeError("engine crashed")
        return "".join(pieces), prepared["prompt"], len(pieces), "stop"


@pytest.fixture
def base_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeEngine()))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _events(response: httpx.Response) -> list[Any]:
    events: list[Any] = []
    for line in response.text.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        events.append(data if data == "[DONE]" else json.loads(data))
    return events


def _chat(base_url: str, **body: Any) -> httpx.Response:
    payload = {"messages": [{"role": "user", "content": "selam"}], **body}
    return httpx.post(f"{base_url}/v1/chat/completions", json=payload, timeout=10)


def test_streamed_context_overflow_is_a_400_before_any_stream(base_url: str) -> None:
    response = _chat(
        base_url,
        messages=[{"role": "user", "content": "kelime " * 40}],
        stream=True,
        max_tokens=8,
    )
    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    error = response.json()["error"]
    assert "exceeds the maximum length (32)" in error["message"]
    assert error["type"] == "invalid_request_error"


def test_non_streamed_context_overflow_is_a_400(base_url: str) -> None:
    response = _chat(base_url, messages=[{"role": "user", "content": "kelime " * 40}])
    assert response.status_code == 400
    assert "exceeds the maximum length" in response.json()["error"]["message"]


def test_a_stream_carries_deltas_finish_usage_and_done(base_url: str) -> None:
    response = _chat(base_url, stream=True, stream_options={"include_usage": True})
    assert response.status_code == 200
    events = _events(response)
    assert events[-1] == "[DONE]"
    deltas = [
        e["choices"][0]["delta"].get("content", "")
        for e in events[:-1]
        if isinstance(e, dict) and e.get("choices")
    ]
    assert "".join(deltas) == "Merhaba dunya"
    finishes = [e["choices"][0]["finish_reason"] for e in events[:-1] if e.get("choices")]
    assert finishes[-1] == "stop"
    usage = next(e["usage"] for e in events[:-1] if isinstance(e, dict) and "usage" in e)
    assert usage == {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}


def test_a_failure_after_the_stream_started_is_an_error_event(base_url: str) -> None:
    response = _chat(base_url, stream=True, fail="mid")
    # The header is already sent; the error is reported inside the stream and the stream closes.
    assert response.status_code == 200
    events = _events(response)
    assert events[-1] == "[DONE]"
    errors = [e for e in events if isinstance(e, dict) and "error" in e]
    assert len(errors) == 1
    assert errors[0]["error"]["code"] == 500
    assert "engine crashed" in errors[0]["error"]["message"]
    # The part generated before the error is not lost; there is no finish event.
    assert any(
        e.get("choices") and e["choices"][0].get("delta", {}).get("content") == "Merhaba"
        for e in events
        if isinstance(e, dict)
    )
    assert not any(
        e.get("choices") and e["choices"][0].get("finish_reason")
        for e in events
        if isinstance(e, dict)
    )


def test_health_and_models(base_url: str) -> None:
    assert httpx.get(f"{base_url}/health", timeout=5).json() == {"status": "ok"}
    models = httpx.get(f"{base_url}/v1/models", timeout=5).json()["data"]
    assert models == [
        {"id": "sahte-model", "object": "model", "owned_by": "akort", "max_model_len": 32}
    ]
    assert httpx.get(f"{base_url}/yok", timeout=5).status_code == 404
