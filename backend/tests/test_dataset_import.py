"""Uzak veri seti import'u ve JSONL satir bolme.

Gercek hata: `stanfordnlp/imdb` iceri aktarildiginda 500 satirin 11'i
"Unterminated string" ile reddedildi. Neden: IMDB yorumlarinda U+0085 (NEL)
karakteri var, `json.dumps(..., ensure_ascii=False)` onu HAM birakiyor ve
`str.splitlines()` onu satir sonu sayip gecerli bir JSONL satirini ikiye
boluyordu. Bu, iceri aktarilan veriye ozgu degildi: ayni karakteri iceren
bir dosya ELLE yuklendiginde de bozulurdu.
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
    # Kacisli yazilir ama ICERIK degismez.
    assert parsed[0]["text"] == f"once{separator}sonra"


@pytest.mark.parametrize("separator", [NEL, LINE_SEPARATOR, PARAGRAPH_SEPARATOR])
def test_reader_tolerates_files_written_by_other_tools(separator: str) -> None:
    """Baska bir arac HAM ayirici yazmis olabilir; okuyucu bolmemelidir."""
    raw = json.dumps({"text": f"a{separator}b"}, ensure_ascii=False).encode("utf-8") + b"\n"

    parsed, errors = parse_jsonl(raw)
    assert errors == [], "gecerli tek satir ikiye bolunmemeli"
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

    # Farkli adlandirma da yakalanir.
    suggested = suggest_mapping(["review", "sentiment"], DatasetFormat.TEXT_CLASSIFICATION)
    assert suggested == {"text": "review", "label": "sentiment"}


def test_turkish_column_names_are_suggested() -> None:
    """Turk hukuku veri seti: `soru`/`cevap` taninmiyor, yalnizca `context` oneriliyordu."""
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
    """OpenOrca: sistem istemi ayri kolonda; eslenmezse karisim satirlari istemsiz kalir."""
    suggested = suggest_mapping(
        ["id", "system_prompt", "question", "response"], DatasetFormat.INSTRUCTION
    )
    assert suggested == {"instruction": "question", "output": "response", "system": "system_prompt"}


def test_uncertain_fields_are_left_empty_rather_than_guessed() -> None:
    """Yanlis esleme sessizce kabul edilmektense kullaniciya sorulur."""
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
    """Tablo verisinde ozellik kolon adlari onceden bilinemez.

    Her birini tek tek eslemek anlamsiz olurdu; yalnizca `label` eslenir,
    kalan kolonlar oldugu gibi aktarilir (dogrulayici en az bir ozellik ister).
    """
    rows = [{"Age": "22", "Fare": "7.25", "2urvived": "0"}]
    mapped, _ = map_rows(rows, mapping={"label": "2urvived"}, target=DatasetFormat.TABULAR)

    assert mapped == [{"Age": "22", "Fare": "7.25", "label": "0"}]
    assert "2urvived" not in mapped[0], "eslenen kolon iki kez sayilmamali"


# --- Ek kolonlar ve tekrarlar (RAG icin) ---------------------------------------------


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
    """Hukuk: 13.954 soru, 240 kanun metni. Korpus her metni bir kez almali."""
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
    """RAG olcumunun dayanagi: ayni soru-cevap eslemesi + ek kolonlar, egitimdeki
    veri setiyle AYNI test bolumunu uretir (ince ayarli model test sorularini
    gormemistir). Bolme anahtari yalnizca sema alanlarindan hesaplanir."""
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
    """Canli: 4.000 satirlik OpenOrca aktarimi 31. sayfada 429 alip tumden dustu."""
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
    # Retry-After'a uyulur; baslik yoksa artan bekleme.
    assert waits == [7.0, 4.0]

    # Sinir surerse ham httpx metni yerine kodlu, anlasilir hata.
    waits.clear()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(429))
    ) as client:
        with pytest.raises(ConflictError) as raised:
            await dataset_import._hf_get(client, "/rows?dataset=a/b", None)
    assert raised.value.code == "hf_rate_limited"
    assert waits == list(dataset_import.HF_RETRY_DELAYS)
    # Asiri Retry-After tavanla sinirlanir.
    big = httpx.Response(429, headers={"Retry-After": "3600"})
    assert dataset_import._retry_after(big, 2.0) == dataset_import.HF_RETRY_AFTER_MAX


async def test_a_lost_connection_is_retried_and_then_explained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canli: aktarim ilk istekte `ConnectError` ile dustu, mesaj yalnizca hata adiydi."""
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
            raise httpx.ConnectError("baglanti kurulamadi", request=request)
        return httpx.Response(200, json={"rows": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(flaky)) as client:
        assert await dataset_import._hf_get(client, "/rows?dataset=a/b", None) == {"rows": []}
    assert waits == [2.0, 4.0]

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("kapali", request=request)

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
    """Hugging Face olmayan depo icin de 401 doner: token'siz, ve kapsami dar token'la.

    Canli (Mac, 2026-10-25): yazim hatali bir ada "veri seti kisitli" deniyordu.
    Yalnizca token'li 403 kesin bir erisim sorunudur.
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
        assert "bulunamadi ya da kisitli" in str(raised.value)
