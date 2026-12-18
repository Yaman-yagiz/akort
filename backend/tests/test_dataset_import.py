"""Remote dataset import and JSONL line splitting.

The real bug: when `stanfordnlp/imdb` was imported, 11 of 500 rows were
rejected with "Unterminated string". Cause: IMDB reviews contain the U+0085
(NEL) character, `json.dumps(..., ensure_ascii=False)` leaves it RAW and
`str.splitlines()` treated it as a line break and split a valid JSONL line in
two. This was not specific to imported data: a file containing the same
character would also break when uploaded BY HAND.
"""

from __future__ import annotations

import json

import pytest
from app.core.errors import ValidationError
from app.models.enums import DatasetFormat
from app.services.dataset_import import (
    map_rows,
    suggest_mapping,
    to_jsonl,
    validate_remote_ref,
)
from app.services.dataset_validation import parse_jsonl, split_jsonl_lines

NEL = chr(0x85)
LINE_SEPARATOR = chr(0x2028)
PARAGRAPH_SEPARATOR = chr(0x2029)


@pytest.mark.parametrize("separator", [NEL, LINE_SEPARATOR, PARAGRAPH_SEPARATOR])
def test_unicode_separators_do_not_split_a_jsonl_row(separator: str) -> None:
    rows = [{"text": f"once{separator}sonra", "label": "1"}, {"text": "ikinci", "label": "0"}]
    blob = to_jsonl(rows)

    parsed, errors = parse_jsonl(blob)
    assert errors == []
    assert len(parsed) == 2
    # Written escaped, but the CONTENT does not change.
    assert parsed[0]["text"] == f"once{separator}sonra"


@pytest.mark.parametrize("separator", [NEL, LINE_SEPARATOR, PARAGRAPH_SEPARATOR])
def test_reader_tolerates_files_written_by_other_tools(separator: str) -> None:
    """Another tool may have written a RAW separator; the reader must not split."""
    raw = json.dumps({"text": f"a{separator}b"}, ensure_ascii=False).encode("utf-8") + b"\n"

    parsed, errors = parse_jsonl(raw)
    assert errors == [], "a single valid row must not be split in two"
    assert len(parsed) == 1


def test_split_jsonl_handles_windows_and_classic_mac_endings() -> None:
    assert split_jsonl_lines("a\r\nb\rc\nd") == ["a", "b", "c", "d"]


def test_remote_ref_must_be_namespaced() -> None:
    assert validate_remote_ref(" stanfordnlp/imdb ") == "stanfordnlp/imdb"
    for bad in ("imdb", "../../etc/passwd", "a/b/c", ""):
        with pytest.raises(ValidationError):
            validate_remote_ref(bad)


def test_mapping_suggestion_matches_common_column_names() -> None:
    suggested = suggest_mapping(["text", "label"], DatasetFormat.TEXT_CLASSIFICATION)
    assert suggested == {"text": "text", "label": "label"}

    # A different naming is caught too.
    suggested = suggest_mapping(["review", "sentiment"], DatasetFormat.TEXT_CLASSIFICATION)
    assert suggested == {"text": "review", "label": "sentiment"}


def test_turkish_column_names_are_suggested() -> None:
    """Turkish law dataset: `soru`/`cevap` were not recognised, only `context` was suggested."""
    suggested = suggest_mapping(
        ["soru", "cevap", "veri türü", "kaynak", "context", "Score"], DatasetFormat.INSTRUCTION
    )
    assert suggested["instruction"] == "soru" and suggested["output"] == "cevap"
    assert suggest_mapping(["Yanıt", "Soru"], DatasetFormat.INSTRUCTION) == {
        "instruction": "Soru",
        "output": "Yanıt",
    }
    assert suggest_mapping(["Metin", "Etiket"], DatasetFormat.TEXT_CLASSIFICATION) == {
        "text": "Metin",
        "label": "Etiket",
    }


def test_a_system_prompt_column_is_suggested_for_the_system_field() -> None:
    """OpenOrca: the system prompt is in a separate column; unmapped, the mixed rows lose it."""
    suggested = suggest_mapping(
        ["id", "system_prompt", "question", "response"], DatasetFormat.INSTRUCTION
    )
    assert suggested == {"instruction": "question", "output": "response", "system": "system_prompt"}


def test_uncertain_fields_are_left_empty_rather_than_guessed() -> None:
    """A wrong mapping is asked to the user rather than silently accepted."""
    suggested = suggest_mapping(["col_a", "col_b"], DatasetFormat.TEXT_CLASSIFICATION)
    assert suggested == {}


def test_import_refuses_to_start_with_an_incomplete_mapping() -> None:
    with pytest.raises(ValidationError) as info:
        map_rows(
            [{"text": "x"}], mapping={"text": "text"}, target=DatasetFormat.TEXT_CLASSIFICATION
        )
    assert info.value.code == "mapping_incomplete"


def test_rows_missing_a_required_value_are_skipped_and_counted() -> None:
    rows = [{"t": "dolu", "l": "1"}, {"t": "", "l": "0"}, {"t": "yine dolu", "l": "1"}]
    mapped, skipped = map_rows(
        rows, mapping={"text": "t", "label": "l"}, target=DatasetFormat.TEXT_CLASSIFICATION
    )
    assert len(mapped) == 2
    assert skipped == 1


def test_tabular_passes_feature_columns_through() -> None:
    """In tabular data the feature column names cannot be known in advance.

    Mapping each one would be pointless; only `label` is mapped, the remaining
    columns are carried over as-is (the validator requires at least one feature).
    """
    rows = [{"Age": "22", "Fare": "7.25", "2urvived": "0"}]
    mapped, _ = map_rows(rows, mapping={"label": "2urvived"}, target=DatasetFormat.TABULAR)

    assert mapped == [{"Age": "22", "Fare": "7.25", "label": "0"}]
    assert "2urvived" not in mapped[0], "a mapped column must not be counted twice"


# --- Extra columns and duplicates (for RAG) ---------------------------------------------


def test_kept_columns_ride_along_without_touching_the_schema_fields() -> None:
    from app.services.dataset_import import map_rows

    rows = [{"soru": "S1", "cevap": "C1", "context": " Kanun metni ", "kaynak": "TCK", "Score": 8}]
    mapped, _ = map_rows(
        rows,
        mapping={"instruction": "soru", "output": "cevap"},
        target=DatasetFormat.INSTRUCTION,
        keep_columns=["context", "kaynak", "Score"],
    )
    assert mapped == [
        {"instruction": "S1", "output": "C1", "context": "Kanun metni", "kaynak": "TCK", "Score": 8}
    ]


@pytest.mark.parametrize(
    ("keep", "code"),
    [
        (["output"], "keep_column_clashes"),
        (["__line__"], "keep_column_clashes"),
        (["soru"], "keep_column_mapped"),
    ],
)
def test_keeping_a_schema_or_already_mapped_column_is_refused(keep: list[str], code: str) -> None:
    from app.services.dataset_import import check_keep_columns

    with pytest.raises(ValidationError) as info:
        check_keep_columns(
            keep,
            mapping={"instruction": "soru", "output": "cevap"},
            target=DatasetFormat.INSTRUCTION,
        )
    assert info.value.code == code


def test_duplicate_rows_are_dropped_once_and_counted() -> None:
    """Law: 13,954 questions, 240 law texts. The corpus must take each text once."""
    from app.services.dataset_import import drop_duplicate_rows, map_rows

    rows = [
        {"context": f"Metin {i % 3}", "kaynak": "TCK" if i % 3 else "Anayasa", "soru": f"S{i}"}
        for i in range(12)
    ]
    mapped, _ = map_rows(
        rows, mapping={"text": "context"}, target=DatasetFormat.RAW_TEXT, keep_columns=["kaynak"]
    )
    unique, removed = drop_duplicate_rows(mapped)
    assert removed == 9
    assert unique == [
        {"text": "Metin 0", "kaynak": "Anayasa"},
        {"text": "Metin 1", "kaynak": "TCK"},
        {"text": "Metin 2", "kaynak": "TCK"},
    ]


def test_kept_columns_do_not_move_rows_between_splits() -> None:
    """The basis of the RAG measurement: the same question-answer mapping + extra columns
    produce the SAME test split as the training dataset (the fine-tuned model has not
    seen the test questions). The split key is computed from the schema fields only."""
    import json

    from app.services.dataset_split import SplitConfig, assign_splits
    from app.services.dataset_validation import validate_content

    plain = [{"instruction": f"Soru {i}", "output": f"Cevap {i}"} for i in range(300)]
    extra = [{**row, "context": f"Kanun {i % 7}", "kaynak": "TCK"} for i, row in enumerate(plain)]

    def splits(rows: list[dict[str, str]]) -> list[str]:
        content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows).encode()
        report = validate_content(content, DatasetFormat.INSTRUCTION)
        assignments, _ = assign_splits(report.rows, SplitConfig())
        return assignments

    with_extra = splits(extra)
    assert with_extra == splits(plain)
    assert set(with_extra) == {"train", "validation", "test"}


async def test_hugging_face_rate_limits_are_waited_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live: a 4,000-row OpenOrca import got a 429 on page 31 and failed entirely."""
    import httpx
    from app.core.errors import ConflictError
    from app.services import dataset_import

    waits: list[float] = []

    async def no_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(dataset_import, "_sleep", no_sleep)
    answers = iter(
        [
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(503),
            httpx.Response(200, json={"rows": [{"row": {"q": "a"}}]}),
        ]
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: next(answers))
    ) as client:
        payload = await dataset_import._hf_get(client, "/rows?dataset=a/b", None)
    assert payload == {"rows": [{"row": {"q": "a"}}]}
    # Retry-After is honoured; without the header, an increasing backoff.
    assert waits == [7.0, 4.0]

    # If the limit persists, a coded, readable error instead of the raw httpx text.
    waits.clear()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(429))
    ) as client:
        with pytest.raises(ConflictError) as raised:
            await dataset_import._hf_get(client, "/rows?dataset=a/b", None)
    assert raised.value.code == "hf_rate_limited"
    assert waits == list(dataset_import.HF_RETRY_DELAYS)
    # An excessive Retry-After is capped.
    big = httpx.Response(429, headers={"Retry-After": "3600"})
    assert dataset_import._retry_after(big, 2.0) == dataset_import.HF_RETRY_AFTER_MAX


async def test_a_lost_connection_is_retried_and_then_explained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live: import failed on the first request (`ConnectError`); the message was only its name."""
    import httpx
    from app.core.errors import ConflictError
    from app.services import dataset_import

    waits: list[float] = []

    async def no_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(dataset_import, "_sleep", no_sleep)
    attempts = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise httpx.ConnectError("could not connect", request=request)
        return httpx.Response(200, json={"rows": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(flaky)) as client:
        assert await dataset_import._hf_get(client, "/rows?dataset=a/b", None) == {"rows": []}
    assert waits == [2.0, 4.0]

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(down)) as client:
        with pytest.raises(ConflictError) as raised:
            await dataset_import._hf_get(client, "/rows?dataset=a/b", None)
    assert raised.value.code == "hf_unreachable"
    assert "ConnectError" in str(raised.value)


@pytest.mark.parametrize(
    ("token", "status", "code"),
    [
        (None, 401, "hf_not_found_or_gated"),
        (None, 403, "hf_not_found_or_gated"),
        ("hf_qa_token", 401, "hf_not_found_or_gated"),
        ("hf_qa_token", 403, "gated_dataset"),
    ],
)
async def test_an_ambiguous_refusal_names_both_possibilities(
    token: str | None, status: int, code: str
) -> None:
    """A non-Hugging Face repo also returns 401: without a token, and with a narrow-scope token.

    Live (Mac, 2026-10-25): a misspelled name was reported as "dataset restricted".
    Only a 403 with a token is a definite access problem.
    """
    import httpx
    from app.core.errors import ConflictError
    from app.services import dataset_import

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(status))
    ) as client:
        with pytest.raises(ConflictError) as raised:
            await dataset_import._hf_get(client, "/splits?dataset=yok/boyle-bir-sey", token)
    assert raised.value.code == code
    if code == "hf_not_found_or_gated":
        assert "was not found or is gated" in str(raised.value)
