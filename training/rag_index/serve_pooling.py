"""Engine for the embedding and reranking session (Chat with documents).

The RAG index is produced by `embed.py` in this directory, with
sentence-transformers. The query embedding during chat must be computed
with the SAME library and the same code; another engine (e.g. vLLM's
embedding implementation) can produce vectors that do not match the index
because of a small difference in pooling or normalization, and retrieval
silently degrades. That is why this script runs in the rag-index image on
NVIDIA too.

`config.json` (backend/app/workers/inference_runner.py):
  pooling_mode        "embed" | "rerank"
  served_model_name   the clients' `model` field
  base_model_ref      Hub id or path
  checkpoint_prefix   weights of the fine-tuned version in the registry
  host / port         address to listen on

Endpoints (OpenAI and vLLM's rerank format):
  GET  /health, GET /v1/models
  POST /v1/embeddings  {"input": str | [str], "normalize": bool,
                        "encoding_format": "float" | "base64"}
  POST /v1/rerank      {"query": str, "documents": [str], "top_n": int}
"""

from __future__ import annotations

import base64
import json
import struct
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.reporter import WORKSPACE, download_prefix, load_config

MAX_INPUTS = 256
MAX_CHARS = 16_000


def log(message: str) -> None:
    print(f"[pooling] {message}", flush=True)


class RequestError(Exception):
    """Client error (400)."""


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_model(spec: dict[str, Any]) -> str:
    """Model to load: the downloaded directory of the fine-tuned version, or a Hub id.

    If the requested version does not download, there is NO fallback to the
    base model: another model's vectors do not match the index, and
    retrieval silently breaks.
    """
    prefix = spec.get("checkpoint_prefix")
    base = spec.get("base_model_ref")
    if not prefix:
        if not base:
            raise RuntimeError("No model reference (base_model_ref).")
        return str(base)
    target = WORKSPACE / "model"
    count = download_prefix(str(prefix), target)
    if not count:
        raise RuntimeError(
            f"Could not download the checkpoint: {prefix}. Did not fall back to the base model."
        )
    log(f"Checkpoint downloaded: {count} files ({prefix}).")
    # A sentence-transformers directory (`modules.json`) or a plain model (`config.json`).
    for marker in ("modules.json", "config.json"):
        found = sorted(target.rglob(marker))
        if found:
            return str(found[0].parent)
    raise RuntimeError(
        f"No model in the checkpoint: {sorted(p.name for p in target.rglob('*'))[:10]}"
    )


def encode_vector(vector: Any, encoding: str) -> list[float] | str:
    """OpenAI format: a plain list, or base64 of float32 (little-endian) bytes.

    The openai client asks for base64 when `encoding_format` is not given and
    decodes it itself.
    """
    values = [float(v) for v in vector]
    if encoding == "base64":
        return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode("ascii")
    return [round(v, 7) for v in values]


class PoolingEngine:
    def __init__(self, spec: dict[str, Any]) -> None:
        self.name = str(spec["served_model_name"])
        self.mode = str(spec.get("pooling_mode") or "embed")
        if self.mode not in {"embed", "rerank"}:
            raise RuntimeError(f"Unknown pooling mode: {self.mode!r}")
        reference = resolve_model(spec)
        target = device()
        log(f"Loading the model: {reference} ({self.mode}, {target})")
        if self.mode == "embed":
            from sentence_transformers import SentenceTransformer

            self.model: Any = SentenceTransformer(reference, device=target)
            self.dimensions = int(self.model.get_sentence_embedding_dimension() or 0)
        else:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(reference, device=target)
            self.dimensions = 0
        self.lock = threading.Lock()
        log("Model ready.")

    def embed(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.mode != "embed":
            raise RequestError("This session serves a reranking model; use /v1/rerank.")
        raw = body.get("input")
        texts = [raw] if isinstance(raw, str) else raw
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            raise RequestError("'input' must be a non-empty string or a list of strings.")
        if len(texts) > MAX_INPUTS or any(len(t) > MAX_CHARS for t in texts):
            raise RequestError(f"At most {MAX_INPUTS} texts, each up to {MAX_CHARS} characters.")
        normalize = bool(body.get("normalize", True))
        encoding = body.get("encoding_format") or "float"
        if encoding not in {"float", "base64"}:
            raise RequestError("'encoding_format' must be 'float' or 'base64'.")
        with self.lock:
            vectors = self.model.encode(
                texts, normalize_embeddings=normalize, show_progress_bar=False
            )
        tokens = sum(len(text.split()) for text in texts)
        return {
            "object": "list",
            "model": self.name,
            "data": [
                {"object": "embedding", "index": i, "embedding": encode_vector(vec, encoding)}
                for i, vec in enumerate(vectors)
            ],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    def rerank(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.mode != "rerank":
            raise RequestError("This session serves an embedding model; use /v1/embeddings.")
        query = body.get("query")
        documents = body.get("documents")
        if not isinstance(query, str) or not query.strip():
            raise RequestError("'query' must be a non-empty string.")
        if not isinstance(documents, list) or not all(isinstance(d, str) for d in documents):
            raise RequestError("'documents' must be a list of strings.")
        if len(documents) > MAX_INPUTS or any(len(d) > MAX_CHARS for d in documents):
            raise RequestError(
                f"At most {MAX_INPUTS} documents, each up to {MAX_CHARS} characters."
            )
        with self.lock:
            scores = self.model.predict(
                [(query, document) for document in documents], show_progress_bar=False
            )
        ranked = sorted(
            ({"index": i, "relevance_score": float(score)} for i, score in enumerate(scores)),
            key=lambda item: item["relevance_score"],
            reverse=True,
        )
        top_n = body.get("top_n")
        if isinstance(top_n, int) and top_n > 0:
            ranked = ranked[:top_n]
        return {"model": self.name, "results": ranked}


def make_handler(engine: PoolingEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json(200, {"status": "ok", "mode": engine.mode})
            elif self.path == "/v1/models":
                self._json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": engine.name, "object": "model", "mode": engine.mode}],
                    },
                )
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/v1/embeddings":
                    self._json(200, engine.embed(body))
                elif self.path == "/v1/rerank":
                    self._json(200, engine.rerank(body))
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except RequestError as exc:
                self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except ValueError:
                self._json(400, {"error": {"message": "Invalid JSON."}})
            except Exception as exc:  # engine error: let the client see the cause
                log(f"request error: {type(exc).__name__}: {exc}")
                self._json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"[:500]}})

    return Handler


def main() -> int:
    spec = load_config()
    engine = PoolingEngine(spec)
    host = str(spec.get("host") or "127.0.0.1")
    port = int(spec.get("port") or 8000)
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    log(f"Listening: {host}:{port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
