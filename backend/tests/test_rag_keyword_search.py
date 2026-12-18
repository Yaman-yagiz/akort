"""Keyword search: Turkish case folding and natural-language questions (BUG-rag-5).

Two problems were measured in live QA:
  - `to_tsvector('simple')` + database `en_US` ctype: "Işığın" -> "işığın",
    which does not match "ışığın" in the query; "IĞDIR'IN" -> "iğdir" but the
    text has "iğdır". Phrases appearing VERBATIM in the text could not be found.
  - `plainto_tsquery` ANDed every word: 52 of 52 Turkish questions returned
    0 results, and hybrid search degraded to pure vector.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from sqlalchemy import text

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

DOCUMENTS = [
    # 0
    "Işık Hızı\n\nIşığın boşluktaki hızı saniyede yaklaşık üç yüz bin kilometredir.",
    # 1
    "Iğdır ve Çevresi\n\nIğdır'ın iklimi karasaldır. Ova verimlidir ve kayısı yetişir.",
    # 2
    "Çay Tarımı\n\nÇay, Rize çevresinde yetişir. İlk hasat mayıs ayında başlar. "
    "Yapraklar fabrikada kurutulur.",
    # 3
    "Ürün kodu XK-4471 için garanti süresi 24 aydır. Kapalı alanda kullanılmalıdır.",
    # 4
    "Ürün kodu XK-4472 için garanti süresi 12 aydır. Nemli ortamda kullanılmamalıdır.",
    # 5
    "Ankara Türkiye'nin başkentidir ve 1923 yılından beri bu görevi sürdürür.",
    # 6
    "Çanakkale Boğazı Marmara Denizi ile Ege Denizi'ni birbirine bağlar.",
]


async def _corpus(session: Any, project_id: uuid.UUID, documents: list[str]) -> Any:
    from app.models.rag import RagChunk, RagCorpus

    corpus = RagCorpus(
        project_id=project_id,
        name=f"kw-{uuid.uuid4().hex[:8]}",
        text_field="text",
        chunk_size=512,
        chunk_overlap=0,
        chunk_count=len(documents),
    )
    session.add(corpus)
    await session.flush()
    session.add_all(
        [
            RagChunk(corpus_id=corpus.id, ordinal=i, text=body, source_row=i, token_estimate=1)
            for i, body in enumerate(documents)
        ]
    )
    await session.flush()
    return corpus


async def _ordinals(session: Any, corpus_id: uuid.UUID, query: str, top_k: int = 5) -> list[int]:
    from app.services.rag import keyword_search

    hits = await keyword_search(session, corpus_id=corpus_id, query=query, top_k=top_k)
    return [ordinal for ordinal, _ in hits]


async def test_python_fold_matches_the_sql_fold(session: Any) -> None:
    """The query side (Python) and the document side (SQL) must apply the SAME folding."""
    from app.services.rag import search_fold

    samples = [
        "IĞDIR'IN İKLİMİ",
        "Işığın boşluktaki hızı",
        "ÇANAKKALE BOĞAZI tarihîdir; âşık, kâr ve hâlâ şapkalı yazılır.",
        "İstanbul ve ılık — Öğrenciler “Çanakkale Geçilmez” der. ÜÇÜNCÜ ŞUBE",
        "XK-4471 / CVE-2024-3094 / Model v2.6",
        "İstanbul (birlesik nokta)",
        "Î Û Â î û â",
    ]
    for sample in samples:
        folded = (
            await session.execute(text("SELECT rag_search_fold(:value)"), {"value": sample})
        ).scalar_one()
        assert folded == search_fold(sample), sample
    assert search_fold("IĞDIR'IN İKLİMİ") == "igdir'in iklimi"
    assert search_fold("Işığın") == search_fold("ışığın") == "isigin"


async def test_the_fold_function_is_immutable_and_indexed(session: Any) -> None:
    volatility = (
        await session.execute(
            text("SELECT provolatile::text FROM pg_proc WHERE proname = 'rag_search_fold'")
        )
    ).scalar_one()
    assert volatility == "i"
    definition = (
        await session.execute(
            text("SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_rag_chunks_text_search'")
        )
    ).scalar_one()
    assert "gin" in definition.lower() and "rag_search_fold" in definition


async def test_turkish_case_and_diacritics_do_not_block_a_match(
    session: Any, seeded: dict[str, Any]
) -> None:
    corpus = await _corpus(session, seeded["project_id"], DOCUMENTS)
    # Sentence-initial "Işığın" must be found with a lower-case query, "Iğdır'ın" with
    # an upper-case query, and both with an accent-free spelling.
    assert (await _ordinals(session, corpus.id, "ışığın boşluktaki hızı"))[0] == 0
    assert (await _ordinals(session, corpus.id, "isigin bosluktaki hizi"))[0] == 0
    assert (await _ordinals(session, corpus.id, "IĞDIR'IN İKLİMİ"))[0] == 1
    assert (await _ordinals(session, corpus.id, "igdir iklimi"))[0] == 1
    assert (await _ordinals(session, corpus.id, "ÇANAKKALE BOĞAZI"))[0] == 6


async def test_a_natural_language_question_finds_its_document(
    session: Any, seeded: dict[str, Any]
) -> None:
    """Because of question words and suffixes the AND query never returned results."""
    corpus = await _corpus(session, seeded["project_id"], DOCUMENTS)
    assert (await _ordinals(session, corpus.id, "Çay hasadı hangi ayda başlar?"))[0] == 2
    assert (await _ordinals(session, corpus.id, "Türkiye'nin başkenti neresidir?"))[0] == 5
    assert (await _ordinals(session, corpus.id, "Iğdır'ın iklimi nasıldır?"))[0] == 1
    assert (await _ordinals(session, corpus.id, "Işık boşlukta ne kadar hızlı gider?"))[0] == 0


async def test_codes_and_numbers_still_match_exactly(session: Any, seeded: dict[str, Any]) -> None:
    """The reason keyword search exists: product codes, error numbers."""
    corpus = await _corpus(session, seeded["project_id"], DOCUMENTS)
    hits = await _ordinals(session, corpus.id, "XK-4471")
    assert hits[0] == 3
    # A code containing digits is not split and not matched as a prefix: 4472 is a different code.
    assert 4 not in hits
    assert (await _ordinals(session, corpus.id, "xk-4472 garanti"))[0] == 4
    assert (await _ordinals(session, corpus.id, "1923"))[0] == 5


async def test_queries_are_built_only_from_sanitized_tokens(
    session: Any, seeded: dict[str, Any]
) -> None:
    """Users cannot write tsquery syntax; operators are whitespace, not errors."""
    from app.services.rag import compile_keyword_query, parse_keyword_query

    corpus = await _corpus(session, seeded["project_id"], DOCUMENTS)
    for hostile in (
        "a & b | !c:*",
        "'); DROP TABLE rag_chunks; --",
        "(((",
        "<-> <2>",
        "\\",
        "x:*A & 12'3 | !!",
    ):
        await _ordinals(session, corpus.id, hostile)  # must not raise a syntax error
    # Only question/stop words: no query, no results (not an error).
    assert parse_keyword_query("Nedir? Ne mi? Hangi?").is_empty()
    assert await _ordinals(session, corpus.id, "nedir ne mi") == []
    assert await compile_keyword_query(session, "IĞDIR'IN İKLİMİ nedir?") == (
        "'igdir':* | 'iklim':*"
    )
    # A word with digits goes through the same parser as the document side and is ANDed.
    assert await compile_keyword_query(session, "XK-4471 kodu") == ("'kodu':* | ('xk' & '-4471')")


async def test_equal_scores_are_ordered_by_ordinal(session: Any, seeded: dict[str, Any]) -> None:
    corpus = await _corpus(session, seeded["project_id"], ["Aynı metin burada."] * 8)
    assert await _ordinals(session, corpus.id, "metin", top_k=5) == [0, 1, 2, 3, 4]


async def test_keyword_search_can_use_the_folded_gin_index(session: Any) -> None:
    """The document expression in the query must be identical to the GIN index expression.

    On a small table the planner picks a full scan or the corpus btree; here only
    the expression match (that the index CAN BE USED) is measured.
    """
    from app.services.rag import KEYWORD_DOCUMENT_SQL, KEYWORD_SEARCH_SQL, compile_keyword_query

    # The search query uses this expression verbatim (in both scoring and filtering).
    assert KEYWORD_SEARCH_SQL.count(KEYWORD_DOCUMENT_SQL) == 2

    await session.execute(text("SET LOCAL enable_seqscan = off"))
    await session.execute(text("SET LOCAL enable_indexscan = off"))
    tsquery = await compile_keyword_query(session, "Iğdır iklimi")
    statement = (
        "EXPLAIN SELECT c.ordinal FROM rag_chunks AS c "  # noqa: S608 - constant expression
        f"WHERE {KEYWORD_DOCUMENT_SQL} @@ CAST(:tsquery AS tsquery)"
    )
    plan = "\n".join(
        row[0] for row in (await session.execute(text(statement), {"tsquery": tsquery})).all()
    )
    assert "ix_rag_chunks_text_search" in plan, plan
