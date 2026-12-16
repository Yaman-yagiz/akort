"""Gomme ve yeniden siralama oturumunun motoru (Belgelerle sohbet).

RAG indeksi bu dizindeki `embed.py` ile, sentence-transformers'la uretilir.
Sohbet sirasindaki sorgunun gommesi AYNI kutuphane ve ayni kodla
hesaplanmalidir; baska bir motor (or. vLLM'in gomme uygulamasi) havuzlama ya
da normalizasyonda ufak farkla indeksle uyusmayan vektor uretebilir ve
getirme sessizce kotulesir. Bu yuzden NVIDIA'da da bu betik rag-index
imajinda kosar.

`config.json` (backend/app/workers/inference_runner.py):
  pooling_mode        "embed" | "rerank"
  served_model_name   istemcilerin `model` alani
  base_model_ref      Hub kimligi ya da yolu
  checkpoint_prefix   kayit defterindeki ince ayarli versiyonun agirliklari
  host / port         dinlenecek adres

Uclar (OpenAI ve vLLM'in yeniden siralama bicimi):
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
    """Istemcinin hatasi (400)."""


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_model(spec: dict[str, Any]) -> str:
    """Yuklenecek model: ince ayarli versiyonun indirilen dizini ya da Hub kimligi.

    Istenen versiyon inmezse taban modele DUSULMEZ: baska bir modelin
    vektorleri indeksle eslesmez, getirme sessizce bozulur.
    """
    prefix = spec.get("checkpoint_prefix")
    base = spec.get("base_model_ref")
    if not prefix:
        if not base:
            raise RuntimeError("Model referansi yok (base_model_ref).")
        return str(base)
    target = WORKSPACE / "model"
    count = download_prefix(str(prefix), target)
    if not count:
        raise RuntimeError(f"Checkpoint indirilemedi: {prefix}. Taban modele dusulmedi.")
    log(f"Checkpoint indirildi: {count} dosya ({prefix}).")
    # sentence-transformers dizini (`modules.json`) ya da duz model (`config.json`).
    for marker in ("modules.json", "config.json"):
        found = sorted(target.rglob(marker))
        if found:
            return str(found[0].parent)
    raise RuntimeError(f"Checkpoint'te model yok: {sorted(p.name for p in target.rglob('*'))[:10]}")


def encode_vector(vector: Any, encoding: str) -> list[float] | str:
    """OpenAI bicimi: duz liste ya da float32 (little-endian) baytlarin base64'u.

    openai istemcisi `encoding_format` verilmezse base64 ister ve kendisi cozer.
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
            raise RuntimeError(f"Bilinmeyen havuzlama kipi: {self.mode!r}")
        reference = resolve_model(spec)
        target = device()
        log(f"Model yukleniyor: {reference} ({self.mode}, {target})")
        if self.mode == "embed":
            from sentence_transformers import SentenceTransformer

            self.model: Any = SentenceTransformer(reference, device=target)
            self.dimensions = int(self.model.get_sentence_embedding_dimension() or 0)
        else:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(reference, device=target)
            self.dimensions = 0
        self.lock = threading.Lock()
        log("Model hazir.")

    def embed(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.mode != "embed":
            raise RequestError("Bu oturum yeniden siralama modeli sunar; /v1/rerank kullanin.")
        raw = body.get("input")
        texts = [raw] if isinstance(raw, str) else raw
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            raise RequestError("'input' bos olmayan bir metin ya da metin listesi olmali.")
        if len(texts) > MAX_INPUTS or any(len(t) > MAX_CHARS for t in texts):
            raise RequestError(f"En fazla {MAX_INPUTS} metin, her biri {MAX_CHARS} karakter.")
        normalize = bool(body.get("normalize", True))
        encoding = body.get("encoding_format") or "float"
        if encoding not in {"float", "base64"}:
            raise RequestError("'encoding_format' 'float' ya da 'base64' olmali.")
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
            raise RequestError("Bu oturum gomme modeli sunar; /v1/embeddings kullanin.")
        query = body.get("query")
        documents = body.get("documents")
        if not isinstance(query, str) or not query.strip():
            raise RequestError("'query' bos olmayan bir metin olmali.")
        if not isinstance(documents, list) or not all(isinstance(d, str) for d in documents):
            raise RequestError("'documents' bir metin listesi olmali.")
        if len(documents) > MAX_INPUTS or any(len(d) > MAX_CHARS for d in documents):
            raise RequestError(f"En fazla {MAX_INPUTS} belge, her biri {MAX_CHARS} karakter.")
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

        def do_GET(self) -> None:  # noqa: N802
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
                self._json(404, {"error": {"message": "bulunamadi"}})

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/v1/embeddings":
                    self._json(200, engine.embed(body))
                elif self.path == "/v1/rerank":
                    self._json(200, engine.rerank(body))
                else:
                    self._json(404, {"error": {"message": "bulunamadi"}})
            except RequestError as exc:
                self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except ValueError:
                self._json(400, {"error": {"message": "Gecersiz JSON."}})
            except Exception as exc:  # motor hatasi: istemci nedenini gorsun
                log(f"istek hatasi: {type(exc).__name__}: {exc}")
                self._json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"[:500]}})

    return Handler


def main() -> int:
    spec = load_config()
    engine = PoolingEngine(spec)
    host = str(spec.get("host") or "127.0.0.1")
    port = int(spec.get("port") or 8000)
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    log(f"Dinleniyor: {host}:{port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
