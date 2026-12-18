"""RAG jobs (indexing, evaluation): measurement accuracy.

- BUG-rag-6: metrics were reported for k larger than top_k (with top_k=2,
  precision@5 = found/5); with top_k=20/100 there was no @10 at all.
- BUG-rag-7 (worker share): chunks are embedded in the "passage" role, queries in
  the "query" role; queries are embedded with the INDEX's stored policy.
- Missing feature: the truncated chunk count is written to the index record and shown in the API.
- BUG-rag-14: the error message kept the START of the container output and lost the
  actual exception on the last line; for an indexing job it said "Egitim".
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from .conftest import requires_docker

# --- k set --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("top_k", "expected"),
    [
        (1, [1]),
        (2, [1, 2]),
        (5, [1, 3, 5]),
        (10, [1, 3, 5, 10]),
        (20, [1, 3, 5, 10, 20]),
        (100, [1, 3, 5, 10, 100]),
    ],
)
def test_metric_cutoffs_never_exceed_the_retrieved_depth(top_k: int, expected: list[int]) -> None:
    from app.services.rag import metric_k_values

    assert metric_k_values(top_k) == expected


# --- Error message -----------------------------------------------------------

ROOT_CAUSE = (
    "OSError: qa-yok/boyle-bir-model-yok-rag-7781 is not a local folder and is not a valid "
    "model identifier listed on 'https://huggingface.co/models'"
)


def _long_failure_log() -> list[str]:
    noise = [
        f"[INFO] Some weights not used: vision_tower.layer.{i}.weight " + "x" * 90
        for i in range(80)
    ]
    traceback = [
        "[ERROR] HATA [runtime] {'message': 'OSError: qa-yok/boyle-bir-model-yok-rag-7781 ...'}",
        "[ERROR] Traceback (most recent call last):",
        '  File "/app/embed.py", line 131, in main',
        "    model = SentenceTransformer(model_ref, token=token)",
        "huggingface_hub.errors.RepositoryNotFoundError: 401 Client Error.",
        "",
        "During handling of the above exception, another exception occurred:",
        "",
        "Traceback (most recent call last):",
        '  File "/app/embed.py", line 131, in main',
        ROOT_CAUSE,
    ]
    return noise + traceback


def test_failure_message_leads_with_the_root_cause() -> None:
    from app.workers.rag_runner import (
        ERROR_MESSAGE_CHARS,
        ContainerFailure,
        failure_message,
        tail_of,
    )

    tail = tail_of(_long_failure_log())
    header = "Indeksleme konteyneri 1 koduyla sonlandi: calisma zamani hatasi."
    # Old format: output INSIDE the message and truncated from the START; the root cause was lost.
    old_style = ContainerFailure(f"{header}\n--- konteyner ciktisi ---\n{tail}")
    assert ROOT_CAUSE not in f"{type(old_style).__name__}: {old_style}"[:4000]

    message = failure_message(ContainerFailure(header, container_log=tail))
    assert message.startswith(f"Kok neden: {ROOT_CAUSE}")
    assert header in message
    assert len(message) <= ERROR_MESSAGE_CHARS
    # The END of the output is kept (not the start).
    assert message.endswith(tail[-200:])


def test_failure_message_without_container_output_keeps_the_exception() -> None:
    from app.workers.rag_runner import failure_message

    message = failure_message(RuntimeError("Beklenen 10 vektor, gelen 9."))
    assert message == "RuntimeError: Beklenen 10 vektor, gelen 9."


def test_root_cause_is_the_last_exception_line() -> None:
    from app.workers.rag_runner import root_cause

    assert root_cause("\n".join(_long_failure_log())) == ROOT_CAUSE
    assert root_cause("AttributeError: 'Gemma3Config' object has no attribute 'hidden_size'") == (
        "AttributeError: 'Gemma3Config' object has no attribute 'hidden_size'"
    )
    assert root_cause("[INFO] her sey yolunda") is None


class _FailingProvider:
    """A fake provider that prints the given lines and ends with exit code 1."""

    def __init__(self, lines: list[str]) -> None:
        self.lines = lines

    async def launch(self, spec: Any) -> Any:
        from app.compute.base import LaunchResult

        return LaunchResult(container_id="fake", started=True)

    async def stream_logs(self, container_id: str) -> AsyncIterator[str]:
        for line in self.lines:
            yield line

    async def wait(self, container_id: str) -> Any:
        from app.compute.base import EXIT_CODE_TO_ERROR, RunOutcome

        code, message = EXIT_CODE_TO_ERROR[1]
        return RunOutcome(exit_code=1, error_code=code, error_message=message)

    async def cleanup(self, container_id: str) -> None:
        return None


async def test_a_failed_indexing_container_is_named_as_indexing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.core.config import settings
    from app.workers import rag_runner

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(rag_runner, "get_provider", lambda: _FailingProvider(_long_failure_log()))
    with pytest.raises(rag_runner.ContainerFailure) as caught:
        await rag_runner._run_rag_container(
            job_id=uuid.uuid4(),
            model_ref="qa-yok/boyle-bir-model-yok-rag-7781",
            mode="embed",
            rows=[{"ordinal": 0, "text": "x"}],
            input_name="chunks.jsonl",
            output_name="embeddings.jsonl",
            purpose="Indeksleme",
        )
    message = rag_runner.failure_message(caught.value)
    assert "Indeksleme konteyneri 1 koduyla sonlandi: calisma zamani hatasi." in message
    assert "Egitim" not in message
    assert message.startswith(f"Kok neden: {ROOT_CAUSE}")


# --- Worker end to end (DB) ----------------------------------------------------

N_CHUNKS = 30
DIMS = 6


async def _setup(
    project_id: uuid.UUID,
    *,
    model_ref: str = "intfloat/multilingual-e5-small",
    embedding_info: dict[str, Any] | None = None,
    ready: bool = True,
) -> dict[str, Any]:
    from app.db.session import session_scope
    from app.models.rag import RagChunk, RagCorpus, RagEmbedding, RagIndex, RagQuerySet
    from app.services.rag import pad_vector

    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(N_CHUNKS, DIMS))
    async with session_scope() as db:
        corpus = RagCorpus(
            project_id=project_id,
            name=f"runner-{uuid.uuid4().hex[:8]}",
            text_field="text",
            chunk_size=512,
            chunk_overlap=0,
            chunk_count=N_CHUNKS,
        )
        db.add(corpus)
        await db.flush()
        chunks = [
            RagChunk(corpus_id=corpus.id, ordinal=i, text=f"parca {i}", token_estimate=2)
            for i in range(N_CHUNKS)
        ]
        db.add_all(chunks)
        index = RagIndex(
            corpus_id=corpus.id,
            label="e5",
            model_ref=model_ref,
            dimensions=DIMS if ready else 384,
            normalized=True,
            status="ready" if ready else "pending",
            embedded_count=N_CHUNKS if ready else 0,
            embedding_info=embedding_info or {},
        )
        db.add(index)
        await db.flush()
        if ready:
            db.add_all(
                [
                    RagEmbedding(
                        index_id=index.id,
                        chunk_id=chunk.id,
                        embedding=pad_vector([float(v) for v in vectors[chunk.ordinal]]),
                    )
                    for chunk in chunks
                ]
            )
        query_set = RagQuerySet(
            corpus_id=corpus.id,
            name="qs",
            query_count=3,
            queries_json=[
                {"query": "birinci soru", "relevant_chunk_ordinals": [0, 1]},
                {"query": "ikinci soru", "relevant_chunk_ordinals": [5]},
                {"query": "ilgilisiz", "relevant_chunk_ordinals": []},
            ],
        )
        db.add(query_set)
        await db.flush()
        return {
            "corpus_id": corpus.id,
            "index_id": index.id,
            "query_set_id": query_set.id,
            "vectors": vectors,
        }


async def _evaluation(project_id: uuid.UUID, setup: dict[str, Any], top_k: int) -> uuid.UUID:
    from app.db.session import session_scope
    from app.models.rag import RagEvaluation

    async with session_scope() as db:
        evaluation = RagEvaluation(
            project_id=project_id,
            index_id=setup["index_id"],
            query_set_id=setup["query_set_id"],
            top_k=top_k,
            retrieval_mode="vector",
            status="queued",
        )
        db.add(evaluation)
        await db.flush()
        return evaluation.id


async def _cleanup(corpus_id: uuid.UUID) -> None:
    from app.db.session import session_scope
    from app.models.rag import RagCorpus
    from sqlalchemy import delete

    async with session_scope() as db:
        await db.execute(delete(RagCorpus).where(RagCorpus.id == corpus_id))


@requires_docker
@pytest.mark.integration
async def test_index_build_records_the_prefix_policy_and_truncation(
    monkeypatch: pytest.MonkeyPatch,
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    from app.db.session import session_scope
    from app.models.rag import RagIndex
    from app.workers import rag_runner

    setup = await _setup(seeded["project_id"], ready=False)
    calls: list[dict[str, Any]] = []

    async def fake_container(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        calls.append(kwargs)
        produced = [
            {"ordinal": row["ordinal"], "vector": [0.1 * (row["ordinal"] + 1)] * DIMS}
            for row in kwargs["rows"]
        ]
        meta = {
            "dimensions": DIMS,
            "prefix_policy": "e5",
            "prefixes": {"passage": "passage: ", "query": "query: "},
            "truncation": {
                "max_seq_length": 128,
                "text_count": N_CHUNKS,
                "truncated_count": 7,
                "truncated_ratio": round(7 / N_CHUNKS, 4),
                "token_count_max": 300,
                "seen_fraction_mean": 0.83,
            },
            "container_log": "[INFO] tamam",
        }
        return produced, meta

    monkeypatch.setattr(rag_runner, "_run_rag_container", fake_container)
    try:
        result = await rag_runner.build_rag_index({}, str(setup["index_id"]))
        assert result["status"] == "ready", result
        assert calls[0]["text_role"] == "passage"
        assert calls[0]["prefix_policy"] == "auto"
        assert calls[0]["purpose"] == "Indeksleme"

        async with session_scope() as db:
            index = await db.get(RagIndex, setup["index_id"])
            assert index is not None
            info = dict(index.embedding_info)
        assert info["prefix_policy"] == "e5"
        assert info["passage_prefix"] == "passage: "
        assert info["query_prefix"] == "query: "
        assert info["max_seq_length"] == 128
        assert info["truncated_chunk_count"] == 7
        assert info["chunk_count"] == N_CHUNKS

        # Must be visible: top-level fields in the API response.
        response = await client.get(
            f"/api/v1/rag/corpora/{setup['corpus_id']}/indexes", headers=researcher_headers
        )
        assert response.status_code == 200, response.text
        row = response.json()[0]
        assert row["prefix_policy"] == "e5"
        assert row["max_seq_length"] == 128
        assert row["truncated_chunk_count"] == 7
        assert row["truncated_ratio"] == pytest.approx(7 / N_CHUNKS, abs=1e-4)
        assert row["embedding_info"]["seen_fraction_mean"] == 0.83
    finally:
        await _cleanup(setup["corpus_id"])


@requires_docker
@pytest.mark.integration
async def test_unmeasured_index_reports_null_not_zero(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """An index built before this release: truncation was not measured -> None, not 0."""
    setup = await _setup(seeded["project_id"], embedding_info={})
    try:
        response = await client.get(
            f"/api/v1/rag/corpora/{setup['corpus_id']}/indexes", headers=researcher_headers
        )
        row = response.json()[0]
        assert row["truncated_chunk_count"] is None
        assert row["max_seq_length"] is None
        assert row["prefix_policy"] is None
        assert row["embedding_info"] == {}
    finally:
        await _cleanup(setup["corpus_id"])


def _fake_query_container(calls: list[dict[str, Any]], vectors: np.ndarray) -> Any:
    async def fake(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        calls.append(kwargs)
        produced = [
            {"ordinal": row["ordinal"], "vector": [float(v) for v in vectors[row["ordinal"]]]}
            for row in kwargs["rows"]
        ]
        return produced, {"dimensions": DIMS, "container_log": ""}

    return fake


@requires_docker
@pytest.mark.integration
@pytest.mark.parametrize(
    ("top_k", "expected_ks"),
    [(2, [1, 2]), (20, [1, 3, 5, 10, 20])],
)
async def test_evaluation_reports_only_retrieved_ranks_and_uses_the_index_policy(
    monkeypatch: pytest.MonkeyPatch,
    seeded: dict[str, Any],
    top_k: int,
    expected_ks: list[int],
) -> None:
    from app.db.session import session_scope
    from app.models.rag import RagEvaluation
    from app.workers import rag_runner

    setup = await _setup(seeded["project_id"], embedding_info={"prefix_policy": "e5"})
    calls: list[dict[str, Any]] = []
    query_vectors = np.random.default_rng(11).normal(size=(3, DIMS))
    monkeypatch.setattr(
        rag_runner, "_run_rag_container", _fake_query_container(calls, query_vectors)
    )
    try:
        evaluation_id = await _evaluation(seeded["project_id"], setup, top_k)
        result = await rag_runner.run_rag_evaluation({}, str(evaluation_id))
        assert result["status"] == "completed", result

        assert calls[0]["text_role"] == "query"
        assert calls[0]["prefix_policy"] == "e5"
        assert calls[0]["purpose"] == "Degerlendirme (sorgu gomme)"

        async with session_scope() as db:
            evaluation = await db.get(RagEvaluation, evaluation_id)
            assert evaluation is not None
            metrics = dict(evaluation.results_json)
            per_query = list(evaluation.per_query_json)
        ks = sorted({int(key.split("@")[1]) for key in metrics if "@" in key})
        assert ks == expected_ks, sorted(metrics)
        # Exact search: every query returns top_k results.
        assert all(len(entry["retrieved"]) == top_k for entry in per_query)
        assert metrics["evaluated_queries"] == 2.0
    finally:
        await _cleanup(setup["corpus_id"])


@requires_docker
@pytest.mark.integration
async def test_queries_of_a_legacy_index_stay_unprefixed(
    monkeypatch: pytest.MonkeyPatch, seeded: dict[str, Any]
) -> None:
    """An index with no record was embedded without a prefix; queries must be too."""
    from app.workers import rag_runner

    setup = await _setup(seeded["project_id"], embedding_info={})
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        rag_runner,
        "_run_rag_container",
        _fake_query_container(calls, np.ones((3, DIMS))),
    )
    try:
        evaluation_id = await _evaluation(seeded["project_id"], setup, 5)
        await rag_runner.run_rag_evaluation({}, str(evaluation_id))
        assert calls[0]["prefix_policy"] == "none"
    finally:
        await _cleanup(setup["corpus_id"])


@requires_docker
@pytest.mark.integration
async def test_failed_evaluation_keeps_the_root_cause(
    monkeypatch: pytest.MonkeyPatch, seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.rag import RagEvaluation
    from app.workers import rag_runner

    setup = await _setup(seeded["project_id"])

    async def failing(**kwargs: Any) -> Any:
        raise rag_runner.ContainerFailure(
            f"{kwargs['purpose']} konteyneri 1 koduyla sonlandi: calisma zamani hatasi.",
            container_log=rag_runner.tail_of(_long_failure_log()),
        )

    monkeypatch.setattr(rag_runner, "_run_rag_container", failing)
    try:
        evaluation_id = await _evaluation(seeded["project_id"], setup, 5)
        result = await rag_runner.run_rag_evaluation({}, str(evaluation_id))
        assert result["status"] == "failed"
        async with session_scope() as db:
            evaluation = await db.get(RagEvaluation, evaluation_id)
            assert evaluation is not None
            message = evaluation.error_message or ""
        assert message.startswith(f"Kok neden: {ROOT_CAUSE}")
        assert "Degerlendirme (sorgu gomme) konteyneri" in message
        assert len(message) <= rag_runner.ERROR_MESSAGE_CHARS
    finally:
        await _cleanup(setup["corpus_id"])
