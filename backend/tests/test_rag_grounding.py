"""Grounding of the RAG answer in the source: word support and numbers not in the source.

Live (2026-10-04): on a question not covered by the corpus both models made up
"cayma hakki 8 yil"; the platform did not measure faithfulness. On stored
evaluations the measure was meaningful: support of RAG answers 0.83-0.88, closed
book 0.48-0.67; answers with a number not in the source 1-16/200 with RAG,
26-91/200 closed book.
"""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from app.services import rag_grounding

from .conftest import requires_docker

CONTEXT = (
    "Türk Borçlar Kanunu m.347: Kiracı, belirsiz süreli kira sözleşmelerinde yasal "
    "fesih dönemlerine uyarak sözleşmeyi her zaman feshedebilir. Fesih bildirimi 30 gün "
    "önceden yazılı yapılır; kira bedeli 1.000 TL'yi aşıyorsa noter şartı aranmaz."
)


def test_an_answer_built_from_the_source_is_supported() -> None:
    check = rag_grounding.grounding(
        "Kiracı sözleşmesini feshedebilir; fesih bildirimi 30 gün önceden yazılı yapılır.",
        [CONTEXT],
    )
    # "sözleşmesini" ~ "sözleşmelerinde": the first 5 letters match.
    assert check["support"] == 1.0
    assert check["unsupported_numbers"] == []


def test_an_invented_number_is_flagged() -> None:
    check = rag_grounding.grounding("Tüketicinin cayma hakkı 8 yıldır.", [CONTEXT])
    assert check["unsupported_numbers"] == ["8"]
    assert check["support"] is not None and check["support"] < 0.5


def test_thousand_separators_do_not_count_as_a_new_number() -> None:
    assert rag_grounding.grounding("Bedel 1000 TL.", [CONTEXT])["unsupported_numbers"] == []
    assert rag_grounding.grounding("Bedel 1.000 TL.", [CONTEXT])["unsupported_numbers"] == []


def test_function_words_and_short_answers_are_handled() -> None:
    # Only frequent words: no content to measure.
    assert rag_grounding.grounding("ve bu da", [CONTEXT])["support"] is None
    assert rag_grounding.content_words("Ve bu, KİRACI için!") == ["kiraci"]


def test_the_summary_counts_answers_with_invented_numbers() -> None:
    rows = [
        {"support": 1.0, "unsupported_numbers": []},
        {"support": 0.5, "unsupported_numbers": ["8"]},
        {"support": None, "unsupported_numbers": []},
    ]
    assert rag_grounding.summarize(rows) == {
        "support_mean": 0.75,
        "answers_with_unsupported_numbers": 1,
        "unsupported_numbers_rate": 0.3333,
    }


async def test_the_end_to_end_runner_records_grounding(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import rag_answers
    from app.workers import rag_runner

    async def fake_generate(
        _client: Any, _url: str, _model: str, _messages: Any, **_: Any
    ) -> dict[str, Any]:
        return {"answer": "Fesih bildirimi 45 gün önceden yapılır.", "latency_ms": 1.0}

    @contextlib.asynccontextmanager
    async def no_db() -> Any:
        class _Session:
            async def execute(self, *_a: Any, **_k: Any) -> Any:
                return SimpleNamespace(all=lambda: [(3, CONTEXT)])

        yield _Session()

    monkeypatch.setattr(rag_answers, "generate", fake_generate)
    monkeypatch.setattr(rag_runner, "session_scope", no_db)
    for generation in ({}, {"context_top_n": 0}):
        per_query: list[dict[str, Any]] = [{}]
        result = await rag_runner._answer_queries(
            ("http://motor", "hukuk"),
            [{"query": "Fesih nasıl?", "reference_answer": "30 gün önceden yazılı."}],
            {0: [(3, 0.9)]},
            per_query,
            uuid.uuid4(),
            generation,
        )
        # In closed book too, the answer is checked against the same number of retrieved chunks.
        assert per_query[0]["unsupported_numbers"] == ["45"]
        assert per_query[0]["answer_support"] is not None
        assert result["answers_with_unsupported_numbers"] == 1
        assert result["grounding_sources"] == rag_answers.DEFAULT_CONTEXT_TOP_N


@pytest.mark.integration
@requires_docker
async def test_the_chat_checks_an_answer_through_the_api(
    client: Any, researcher_headers: dict[str, str], viewer_headers: dict[str, str]
) -> None:
    body = {"answer": "Tüketicinin cayma hakkı 8 yıldır.", "contexts": [CONTEXT]}
    response = await client.post("/api/v1/rag/grounding", json=body, headers=researcher_headers)
    assert response.status_code == 200, response.text
    assert response.json()["unsupported_numbers"] == ["8"]
    denied = await client.post("/api/v1/rag/grounding", json=body, headers=viewer_headers)
    assert denied.status_code == 403
    empty = await client.post(
        "/api/v1/rag/grounding", json={"answer": "x", "contexts": []}, headers=researcher_headers
    )
    assert empty.status_code == 422
