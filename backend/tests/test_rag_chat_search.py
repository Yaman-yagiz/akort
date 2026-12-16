"""Belgelerle sohbet: gomme/yeniden siralama oturumlari ve indekste canli arama.

Kurallar: sorgu, indeksi kuran modeli sunan oturumda gomulur (baska modelin
vektoru anlamsizdir, reddedilir); arama yollari degerlendirmeyle aynidir;
istenirse adaylar yeniden siralanir.
"""

from __future__ import annotations

import json
import sys
import threading
import uuid
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from .conftest import requires_docker
from .test_inference import _base_model_id, local_process  # noqa: F401 - fikstur

REPO = Path(__file__).resolve().parents[2]
DIMS = 8


def _vector(seed: int) -> list[float]:
    import math

    raw = [math.sin(seed * 1.7 + i) for i in range(DIMS)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


# --- Motor (training/rag_index/serve_pooling.py), modelsiz ------------------------------


def _pooling_module() -> Any:
    sys.path.insert(0, str(REPO / "training"))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "serve_pooling", REPO / "training" / "rag_index" / "serve_pooling.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeModel:
    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        self.normalize = kwargs.get("normalize_embeddings")
        return [_vector(len(text)) for text in texts]

    def predict(self, pairs: list[tuple[str, str]], **_: Any) -> list[float]:
        # Sorgu kelimesini iceren belge ustte.
        return [1.0 if pair[0].split()[0] in pair[1] else 0.1 for pair in pairs]


def _engine(mode: str) -> Any:
    module = _pooling_module()
    engine = module.PoolingEngine.__new__(module.PoolingEngine)
    engine.name, engine.mode, engine.model, engine.dimensions = "bge-m3", mode, _FakeModel(), DIMS
    engine.lock = threading.Lock()
    return module, engine


def test_the_pooling_engine_embeds_with_the_requested_normalisation() -> None:
    module, engine = _engine("embed")
    data = engine.embed({"input": ["bir", "iki metin"], "normalize": False})
    assert [item["index"] for item in data["data"]] == [0, 1]
    assert len(data["data"][0]["embedding"]) == DIMS
    assert engine.model.normalize is False
    with pytest.raises(module.RequestError):
        engine.embed({"input": []})
    with pytest.raises(module.RequestError):
        engine.rerank({"query": "x", "documents": ["y"]})  # yanlis kip


def test_the_pooling_engine_returns_base64_vectors_like_openai() -> None:
    """openai istemcisi `encoding_format` vermezse base64 ister ve kendisi cozer."""
    import base64
    import struct

    module, engine = _engine("embed")
    data = engine.embed({"input": "bir", "encoding_format": "base64"})
    raw = base64.b64decode(data["data"][0]["embedding"])
    decoded = struct.unpack(f"<{DIMS}f", raw)
    assert decoded == pytest.approx(_vector(3), abs=1e-6)
    with pytest.raises(module.RequestError):
        engine.embed({"input": "bir", "encoding_format": "int8"})


def test_the_pooling_engine_reranks_best_first() -> None:
    _, engine = _engine("rerank")
    result = engine.rerank(
        {"query": "kanun nedir", "documents": ["hava durumu", "kanun metni", "spor"], "top_n": 2}
    )
    assert [item["index"] for item in result["results"]] == [1, 0]


# --- Oturum kaynagi -------------------------------------------------------------------


def test_embedding_and_reranking_models_get_the_pooling_engine() -> None:
    from app.services.inference import pooling_mode

    assert pooling_mode({"embedding"}) == "embed"
    assert pooling_mode({"reranking"}) == "rerank"
    assert pooling_mode({"llm-sft"}) is None
    # Metin ureten model gomme yapsa da sohbet modelidir.
    assert pooling_mode({"llm-sft", "embedding"}) is None


async def test_a_failed_connection_to_the_engine_is_retried_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canli: 900 aramada bir kez baglanti kurulamadi, motor saglikliydi."""
    import httpx
    from app.services import rag_search

    attempts: list[str] = []

    async def post(self: httpx.AsyncClient, url: str, **kwargs: Any) -> httpx.Response:
        attempts.append(url)
        if len(attempts) == 1:
            raise httpx.ConnectTimeout("baglanti kurulamadi")
        return httpx.Response(200, json={"data": [{"embedding": [1.0]}]})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(rag_search.inference, "api_base_url", lambda record: "http://motor")
    record = SimpleNamespace(name="gomme", served_model_name="bge-m3")
    data = await rag_search._engine_post(record, "/v1/embeddings", {"input": ["x"]})  # type: ignore[arg-type]
    assert data["data"][0]["embedding"] == [1.0] and len(attempts) == 2

    # Ikinci deneme de basarisizsa neden soylenir; sonsuz deneme yok.
    attempts.clear()

    async def down(self: httpx.AsyncClient, url: str, **kwargs: Any) -> httpx.Response:
        attempts.append(url)
        raise httpx.ConnectError("kapali")

    monkeypatch.setattr(httpx.AsyncClient, "post", down)
    from app.core.errors import ConflictError

    with pytest.raises(ConflictError) as raised:
        await rag_search._engine_post(record, "/v1/embeddings", {"input": ["x"]})  # type: ignore[arg-type]
    assert raised.value.code == "inference_unreachable" and len(attempts) == 2


# --- Arama (API) -----------------------------------------------------------------------


def _fake_pooling(calls: list[dict[str, Any]]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append({"path": self.path, "body": body})
            if self.path == "/v1/embeddings":
                payload: dict[str, Any] = {"data": [{"index": 0, "embedding": _vector(3)}]}
            else:
                docs = body["documents"]
                # Son aday ustte: yeniden siralamanin sirayi degistirdigi gorulsun.
                payload = {
                    "results": [
                        {"index": i, "relevance_score": float(i)}
                        for i in reversed(range(len(docs)))
                    ]
                }
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return Handler


@pytest.fixture
def pooling_engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[list[dict[str, Any]], int]]:
    from app.core.config import settings

    # API motora `host.docker.internal` ile gider; o ad Mac'te host'a cozulur,
    # CI'nin Linux'unda cozulmez. Sahte motor bu surecte, 127.0.0.1'de.
    monkeypatch.setattr(settings, "inference_host_alias", "127.0.0.1")
    calls: list[dict[str, Any]] = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _fake_pooling(calls))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield calls, int(server.server_address[1])
    server.shutdown()


async def _index(project_id: uuid.UUID, base_model_id: uuid.UUID | None) -> dict[str, Any]:
    from app.db.session import session_scope
    from app.models.rag import RagChunk, RagCorpus, RagEmbedding, RagIndex
    from app.services.rag import pad_vector

    async with session_scope() as session:
        corpus = RagCorpus(
            project_id=project_id,
            name=f"sohbet-{uuid.uuid4().hex[:6]}",
            text_field="text",
            chunk_size=512,
            chunk_overlap=0,
            chunk_count=6,
        )
        session.add(corpus)
        await session.flush()
        chunks = [
            RagChunk(
                corpus_id=corpus.id,
                ordinal=i,
                text=f"Kanun {i} maddesi hukum metni",
                context=f"Kanun {i}",
                source_row=i,
                token_estimate=5,
            )
            for i in range(6)
        ]
        session.add_all(chunks)
        await session.flush()
        index = RagIndex(
            corpus_id=corpus.id,
            label="bge-m3",
            base_model_id=base_model_id,
            model_ref="BAAI/bge-m3",
            dimensions=DIMS,
            normalized=True,
            status="ready",
            embedded_count=6,
            embedding_info={"query_prefix": "query: "},
        )
        session.add(index)
        await session.flush()
        session.add_all(
            [
                RagEmbedding(
                    index_id=index.id, chunk_id=c.id, embedding=pad_vector(_vector(c.ordinal))
                )
                for c in chunks
            ]
        )
        return {"index_id": index.id, "corpus_id": corpus.id}


async def _pooling_session(
    project_id: uuid.UUID, port: int, *, mode: str, base_model_id: uuid.UUID | None
) -> uuid.UUID:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.schemas.inference import SessionConfig

    async with session_scope() as session:
        record = InferenceSession(
            project_id=project_id,
            name=f"{mode}-oturum",
            base_model_id=base_model_id,
            source_json={"kind": "base_model", "label": "BGE", "pooling_mode": mode, "hf_id": "x"},
            engine="pooling",
            provider_kind="local-process",
            config_json=SessionConfig().model_dump(),
            served_model_name=f"bge-{mode}",
            status="ready",
            ttl_minutes=60,
            ready_at=utcnow(),
            endpoint_port=port,
            container_id=f"process-{port}",
        )
        session.add(record)
        await session.flush()
        return record.id


@pytest.mark.integration
@requires_docker
async def test_a_live_search_embeds_with_the_index_model_and_reranks(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    pooling_engine: tuple[list[dict[str, Any]], int],
) -> None:
    calls, port = pooling_engine
    project = seeded["project_id"]
    bge = await _base_model_id("bge-m3")
    built = await _index(project, bge)
    url = f"/api/v1/rag/indexes/{built['index_id']}/search"

    missing = await client.post(url, json={"query": "Kanun 3"}, headers=researcher_headers)
    assert missing.status_code == 409
    assert missing.json()["code"] == "rag_embedding_session_required"

    other = await _pooling_session(project, port, mode="embed", base_model_id=None)
    mismatch = await client.post(
        url,
        json={"query": "Kanun 3", "embedding_session_id": str(other)},
        headers=researcher_headers,
    )
    assert mismatch.status_code == 409
    assert mismatch.json()["code"] == "rag_embedding_session_mismatch"

    embedder = await _pooling_session(project, port, mode="embed", base_model_id=bge)
    vector = await client.post(
        url,
        json={"query": "Kanun 3", "retrieval_mode": "vector", "top_k": 3},
        headers=researcher_headers,
    )
    assert vector.status_code == 200, vector.text
    body = vector.json()
    assert body["embedding_session_id"] == str(embedder) and not body["reranked"]
    # Sorgu vektoru _vector(3): en yakin parca 3. parca.
    assert body["hits"][0]["ordinal"] == 3 and len(body["hits"]) == 3
    assert body["hits"][0]["context"] == "Kanun 3"
    # Istem degerlendirmeyle ayni bicimde: baglam numarali, soru sonda.
    assert body["prompt"]["user"].startswith("Bağlam:\n[1] Kanun 3")
    assert body["prompt"]["user"].endswith("Soru: Kanun 3")
    from app.services.rag_answers import DEFAULT_SYSTEM_PROMPT

    assert body["prompt"]["system"] == DEFAULT_SYSTEM_PROMPT
    sent = next(c for c in calls if c["path"] == "/v1/embeddings")["body"]
    assert sent["input"] == ["query: Kanun 3"] and sent["normalize"] is True

    no_reranker = await client.post(
        url, json={"query": "Kanun 3", "rerank": True}, headers=researcher_headers
    )
    assert no_reranker.status_code == 409
    assert no_reranker.json()["code"] == "rag_rerank_session_required"

    await _pooling_session(project, port, mode="rerank", base_model_id=None)
    reranked = await client.post(
        url,
        json={
            "query": "Kanun 3",
            "retrieval_mode": "vector",
            "top_k": 2,
            "rerank": True,
            "rerank_top_n": 5,
        },
        headers=researcher_headers,
    )
    assert reranked.status_code == 200, reranked.text
    out = reranked.json()
    assert out["reranked"] is True and len(out["hits"]) == 2
    rerank_call = [c for c in calls if c["path"] == "/v1/rerank"][-1]["body"]
    assert len(rerank_call["documents"]) == 5, "rerank_top_n aday puanlanir"
    # Sahte siralayici son adayi uste koyar: sira vektor siralamasindan farkli.
    assert out["hits"][0]["ordinal"] != body["hits"][0]["ordinal"]

    keyword = await client.post(
        url, json={"query": "maddesi", "retrieval_mode": "keyword"}, headers=researcher_headers
    )
    assert keyword.status_code == 200 and keyword.json()["embedding_session_id"] is None

    # Varsayilan yol vektor (yeniden siralamasiz en iyi olcum); hibrit de calisir.
    default = await client.post(url, json={"query": "Kanun 3"}, headers=researcher_headers)
    assert default.status_code == 200 and default.json()["retrieval_mode"] == "vector"
    hybrid = await client.post(
        url, json={"query": "Kanun 3", "retrieval_mode": "hybrid"}, headers=researcher_headers
    )
    assert hybrid.status_code == 200, hybrid.text
    assert hybrid.json()["hits"] and hybrid.json()["embedding_session_id"] == str(embedder)


@pytest.mark.integration
@requires_docker
async def test_pooling_sessions_refuse_chat_and_chat_sessions_refuse_embeddings(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    pooling_engine: tuple[list[dict[str, Any]], int],
    local_process: list[tuple[str, tuple[Any, ...]]],  # noqa: F811
) -> None:
    from .test_inference import _ready_session

    _, port = pooling_engine
    created = await client.post(
        "/api/v1/inference/sessions",
        json={
            "project_id": str(seeded["project_id"]),
            "name": "bge oturumu",
            "base_model_id": str(await _base_model_id("bge-m3")),
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    assert created.json()["engine"] == "pooling"
    assert created.json()["source_json"]["pooling_mode"] == "embed"

    pooling = await _pooling_session(seeded["project_id"], port, mode="embed", base_model_id=None)
    chat = await client.post(
        f"/api/v1/inference/sessions/{pooling}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "x"}]},
        headers=researcher_headers,
    )
    assert chat.status_code == 409 and chat.json()["code"] == "inference_wrong_engine"
    embedded = await client.post(
        f"/api/v1/inference/sessions/{pooling}/v1/embeddings",
        json={"input": "merhaba"},
        headers=researcher_headers,
    )
    assert embedded.status_code == 200 and embedded.json()["data"][0]["embedding"]
    # Metin ureten oturum isteyen olcumler de gomme oturumunu reddeder.
    probe = await client.post(
        f"/api/v1/inference/sessions/{pooling}/instruction-probes", headers=researcher_headers
    )
    assert probe.status_code == 409 and probe.json()["code"] == "inference_wrong_engine"

    chat_session = await _ready_session(seeded["project_id"], port)
    wrong = await client.post(
        f"/api/v1/inference/sessions/{chat_session}/v1/embeddings",
        json={"input": "merhaba"},
        headers=researcher_headers,
    )
    assert wrong.status_code == 409 and wrong.json()["code"] == "inference_wrong_engine"
