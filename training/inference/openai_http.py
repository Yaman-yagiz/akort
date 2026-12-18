"""OpenAI-compatible HTTP layer (no torch): endpoints of the transformers engine.

The engine uses this module through `make_handler(engine)`. The layer does
not import torch; that is why backend tests (and CI) exercise it directly
with a fake engine.

Interface the engine provides:

- `name`, `max_model_len`
- `encode_chat(messages)` / `encode_text(text)`: prompt encoding
- `prepare(body, input_ids)`: VALIDATES the request (context, max_tokens...)
  and prepares it for generation; raises `RequestError` if invalid
- `generate(prepared, on_text=None) -> (text, prompt, generated, finish)`

Validation happens BEFORE the response header. Previously a streaming
request wrote the 200 header first and the context overflow came later:
the client saw 200 and an empty stream, and the chat screen never showed
the error. An error after the stream has started is reported with an
`error` event in the OpenAI/vLLM format.
"""

from __future__ import annotations

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler
from typing import Any, Protocol


def log(message: str) -> None:
    print(f"[serve] {message}", flush=True)


class RequestError(Exception):
    """Client error (400): returned with an OpenAI-format error body."""


class Engine(Protocol):
    name: str
    max_model_len: int

    def encode_chat(self, messages: Any) -> Any: ...

    def encode_text(self, text: str) -> Any: ...

    def prepare(self, body: dict[str, Any], input_ids: Any) -> Any: ...

    def generate(self, prepared: Any, on_text: Any = None) -> tuple[str, int, int, str]: ...


def _error_body(status: int, message: str) -> dict[str, Any]:
    kind = "invalid_request_error" if status < 500 else "server_error"
    return {"error": {"message": message, "type": kind, "code": status}}


def make_handler(engine: Engine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "akort-transformers/1"

        def log_message(self, format: str, *args: Any) -> None:
            log(f"{self.command} {self.path} -> {args[1] if len(args) > 1 else ''}")

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status: int, message: str) -> None:
            self._json(status, _error_body(status, message))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.name,
                                "object": "model",
                                "owned_by": "akort",
                                "max_model_len": engine.max_model_len,
                            }
                        ],
                    },
                )
            else:
                self._error(404, "Not found.")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise RequestError("The body must be a JSON object.")
                if self.path == "/v1/chat/completions":
                    input_ids = engine.encode_chat(body.get("messages"))
                    self._complete(body, input_ids, chat=True)
                elif self.path == "/v1/completions":
                    prompt = body.get("prompt")
                    if isinstance(prompt, list):
                        prompt = prompt[0] if prompt else ""
                    if not isinstance(prompt, str) or not prompt:
                        raise RequestError("prompt must be a non-empty string.")
                    self._complete(body, engine.encode_text(prompt), chat=False)
                else:
                    self._error(404, "Not found.")
            except (RequestError, ValueError) as exc:
                self._error(400, str(exc))
            except Exception as exc:  # engine error: 500 to the client, process lives on
                log(f"Error: {type(exc).__name__}: {exc}")
                self._error(500, f"{type(exc).__name__}: {exc}")

        def _complete(self, body: dict[str, Any], input_ids: Any, *, chat: bool) -> None:
            # Before the header is written: an invalid request returns 400 JSON.
            prepared = engine.prepare(body, input_ids)
            request_id = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            kind = "chat.completion" if chat else "text_completion"
            if not body.get("stream"):
                text, prompt_tokens, completion_tokens, finish = engine.generate(prepared)
                choice: dict[str, Any] = {"index": 0, "finish_reason": finish}
                if chat:
                    choice["message"] = {"role": "assistant", "content": text}
                else:
                    choice["text"] = text
                self._json(
                    200,
                    {
                        "id": request_id,
                        "object": kind,
                        "created": created,
                        "model": engine.name,
                        "choices": [choice],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            chunk_kind = "chat.completion.chunk" if chat else "text_completion"

            def emit(payload: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            def chunk(delta: dict[str, Any] | str, finish: str | None = None) -> dict[str, Any]:
                choice: dict[str, Any] = {"index": 0, "finish_reason": finish}
                if chat:
                    choice["delta"] = delta
                else:
                    choice["text"] = delta
                return {
                    "id": request_id,
                    "object": chunk_kind,
                    "created": created,
                    "model": engine.name,
                    "choices": [choice],
                }

            try:
                if chat:
                    emit(chunk({"role": "assistant", "content": ""}))
                text, prompt_tokens, completion_tokens, finish = engine.generate(
                    prepared,
                    on_text=lambda piece: emit(chunk({"content": piece} if chat else piece)),
                )
            except Exception as exc:
                # The header is sent: no new HTTP response can be written. The
                # error is reported inside the stream (same format as vLLM), then
                # the stream closes.
                log(f"Error (stream): {type(exc).__name__}: {exc}")
                status = 400 if isinstance(exc, RequestError | ValueError) else 500
                emit(_error_body(status, f"{type(exc).__name__}: {exc}"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            emit(chunk({} if chat else "", finish))
            options = body.get("stream_options") or {}
            if isinstance(options, dict) and options.get("include_usage"):
                emit(
                    {
                        "id": request_id,
                        "object": chunk_kind,
                        "created": created,
                        "model": engine.name,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    }
                )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler
