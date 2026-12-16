"""Vektor aramasi TAM (exact) olmali: degerlendirme bir olcumdur (BUG-rag-10).

Canli QA'da tum indekslerin vektorleri tek HNSW grafiginde duruyordu ve
arama `WHERE index_id = X` filtresini ANN adaylarina SONRADAN uyguluyordu.
`hnsw.ef_search = 40` ve `iterative_scan = off` ile: top_k > ~40 hic
dolmuyor, ayni tablodaki baska indeksler adaylari tuketince 0 sonuc bile
donuyor, sonuc planlayiciya (autovacuum zamanlamasina) gore degisiyordu.

Bu testler en kotu kosulu kasitli olarak kurar: birden cok indeks ayni
tabloda (farkli boyutlar sifirla doldurulmus), guncel istatistik ve
planlayici HNSW'ye itilmis. Beklenen: her zaman min(top_k, parca sayisi)
satir ve numpy ile hesaplanan tam kosinus siralamasinin AYNISI.
"""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pytest
from sqlalchemy import text

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

N_CHUNKS = 90


async def _corpus_with_indexes(
    session: Any, project_id: uuid.UUID, specs: dict[str, tuple[int, int]]
) -> tuple[Any, dict[str, tuple[Any, np.ndarray]]]:
    """Bir korpus + `specs` = {etiket: (boyut, tohum)} kadar indeks kurar."""
    from app.models.rag import RagChunk, RagCorpus, RagEmbedding, RagIndex
    from app.services.rag import pad_vector

    corpus = RagCorpus(
        project_id=project_id,
        name=f"exact-{uuid.uuid4().hex[:8]}",
        text_field="text",
        chunk_size=512,
        chunk_overlap=0,
        chunk_count=N_CHUNKS,
    )
    session.add(corpus)
    await session.flush()
    chunks = [
        RagChunk(corpus_id=corpus.id, ordinal=i, text=f"parca {i} metni", token_estimate=3)
        for i in range(N_CHUNKS)
    ]
    session.add_all(chunks)
    await session.flush()

    built: dict[str, tuple[Any, np.ndarray]] = {}
    for label, (dims, seed) in specs.items():
        index = RagIndex(
            corpus_id=corpus.id,
            label=label,
            model_ref=f"test/{label}",
            dimensions=dims,
            normalized=True,
            status="ready",
            embedded_count=N_CHUNKS,
        )
        session.add(index)
        await session.flush()
        rng = np.random.default_rng(seed)
        # Kumelenmis vektorler: HNSW grafigindeki komsuluklar indeksler
        # arasinda karisir; tek bir indeksin satirlari adaylarin azinligidir.
        centers = rng.normal(size=(4, dims))
        vectors = centers[rng.integers(0, 4, size=N_CHUNKS)] + 0.35 * rng.normal(
            size=(N_CHUNKS, dims)
        )
        vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
        session.add_all(
            [
                RagEmbedding(
                    index_id=index.id,
                    chunk_id=chunk.id,
                    embedding=pad_vector([float(v) for v in vectors[chunk.ordinal]]),
                )
                for chunk in chunks
            ]
        )
        await session.flush()
        built[label] = (index, vectors)
    return corpus, built


def _exact_ranking(vectors: np.ndarray, query: np.ndarray) -> list[tuple[int, float]]:
    matrix = vectors.astype(np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    q = query.astype(np.float64)
    q /= np.linalg.norm(q)
    sims = matrix @ q
    order = sorted(range(len(sims)), key=lambda i: (-sims[i], i))
    return [(i, float(sims[i])) for i in order]


async def _push_planner_towards_hnsw(session: Any) -> None:
    """En kotu kosul: guncel istatistik, tam tarama ve siralama pahali."""
    await session.execute(text("ANALYZE rag_embeddings"))
    await session.execute(text("SET LOCAL enable_seqscan = off"))
    await session.execute(text("SET LOCAL enable_sort = off"))


async def test_vector_search_is_exact_and_complete_beyond_ef_search(
    session: Any, seeded: dict[str, Any]
) -> None:
    from app.services.rag import search

    _, built = await _corpus_with_indexes(
        session, seeded["project_id"], {"a": (8, 1), "b": (16, 2), "c": (8, 3), "d": (12, 4)}
    )
    await _push_planner_towards_hnsw(session)

    rng = np.random.default_rng(99)
    for label, (index, vectors) in built.items():
        for _ in range(3):
            query = rng.normal(size=vectors.shape[1]).astype(np.float32)
            expected = _exact_ranking(vectors, query)
            for top_k in (10, 60, 200):
                hits = await search(
                    session, index_id=index.id, query_vector=[float(v) for v in query], top_k=top_k
                )
                # Her zaman min(top_k, parca sayisi): ef_search=40 tavani yok.
                assert len(hits) == min(top_k, N_CHUNKS), (label, top_k, len(hits))
                assert [o for o, _ in hits] == [o for o, _ in expected[:top_k]], (label, top_k)
                for (_, got), (_, want) in zip(hits, expected, strict=False):
                    assert got == pytest.approx(want, abs=1e-5)


async def test_search_plan_filters_first_and_never_uses_the_shared_hnsw_graph(
    session: Any, seeded: dict[str, Any]
) -> None:
    from app.services.rag import EXACT_VECTOR_SEARCH_SQL, vector_search_params

    _, built = await _corpus_with_indexes(session, seeded["project_id"], {"a": (8, 5), "b": (8, 6)})
    await _push_planner_towards_hnsw(session)

    indexes = {
        row[0]: row[1]
        for row in (
            await session.execute(
                text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename='rag_embeddings'")
            )
        ).all()
    }
    # Filtrenin dayandigi btree: index_id ilk kolon.
    assert any("btree (index_id" in definition for definition in indexes.values()), indexes

    index, vectors = built["a"]
    params = vector_search_params(
        index_id=index.id, query_vector=[float(v) for v in vectors[0]], top_k=60
    )
    plan = "\n".join(
        row[0]
        for row in (await session.execute(text(f"EXPLAIN {EXACT_VECTOR_SEARCH_SQL}"), params)).all()
    )
    assert "ix_rag_embeddings_vector" not in plan, plan
    assert "rag_embeddings_index_id" in plan, plan


async def test_ties_are_broken_by_ordinal(session: Any, seeded: dict[str, Any]) -> None:
    """Esit uzaklikta sira belirsiz olmamali: ayni girdi hep ayni sirayi verir."""
    from app.models.rag import RagEmbedding
    from app.services.rag import pad_vector, search
    from sqlalchemy import update

    _, built = await _corpus_with_indexes(session, seeded["project_id"], {"a": (8, 7)})
    index, _ = built["a"]
    same = pad_vector([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    await session.execute(
        update(RagEmbedding).where(RagEmbedding.index_id == index.id).values(embedding=same)
    )
    hits = await search(
        session, index_id=index.id, query_vector=[1.0, 0, 0, 0, 0, 0, 0, 0], top_k=15
    )
    assert [o for o, _ in hits] == list(range(15))


async def test_hybrid_search_uses_the_same_exact_vector_path(
    session: Any, seeded: dict[str, Any]
) -> None:
    from app.services.rag import RRF_K, hybrid_search

    corpus, built = await _corpus_with_indexes(
        session, seeded["project_id"], {"a": (8, 11), "b": (8, 12), "c": (8, 13)}
    )
    await _push_planner_towards_hnsw(session)
    index, vectors = built["a"]
    query = np.random.default_rng(5).normal(size=8).astype(np.float32)
    expected = _exact_ranking(vectors, query)

    # Anahtar kelime tarafi bos: RRF yalnizca vektor siralamasini tasir.
    hits = await hybrid_search(
        session,
        index_id=index.id,
        corpus_id=corpus.id,
        query_vector=[float(v) for v in query],
        query_text="qqqzzz",
        top_k=30,
    )
    assert [o for o, _ in hits] == [o for o, _ in expected[:30]]
    assert hits[0][1] == pytest.approx(1.0 / (RRF_K + 1), abs=1e-6)
