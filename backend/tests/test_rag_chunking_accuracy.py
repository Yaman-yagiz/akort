"""Parcalama dogrulugu: canli QA'da bulunan hatalarin birim testleri.

Her test bir BUG kimligine baglidir (bkz. canli test `tests_live/test_live_rag.py`).
Parcalama, sonraki her olcumun girdisidir: parca boyutu asilir, parca
sayisi patlar veya cakisma yanlis olculurse degerlendirme yanlis bir
korpus uzerinde yapilmis olur.
"""

from __future__ import annotations

from itertools import pairwise

from app.services.rag import (
    build_chunks,
    preview_chunks,
    split_sentences,
    split_text,
)

_WORDS = ["veri", "sistem", "bölge", "çalışma", "öğrenci", "şehir", "ağaç", "güneş"]


def _sentence(length: int, start: str) -> str:
    """Yaklasik `length` karakterlik, noktayla biten tek cumle."""
    words = [start]
    index = 0
    while len(" ".join(words)) < length - 1:
        words.append(_WORDS[index % len(_WORDS)])
        index += 1
    return " ".join(words)[: length - 1].rstrip() + "."


# Canli testteki "Tasma" belgesi: s1+s2 (161) doldurur, s2 (30) cakisma
# olarak tasinir ve s3 (180) ile birlesince 211 karakterlik parca olusurdu.
OVERFLOW = " ".join(
    [
        _sentence(130, "Birinci"),
        _sentence(30, "Kısa"),
        _sentence(180, "Üçüncü"),
        _sentence(40, "Son"),
    ]
)


def test_carried_overlap_never_pushes_a_chunk_over_its_size() -> None:
    """BUG-rag-1: tasinan cakisma cumlesi + sonraki cumle chunk_size'i asiyordu."""
    chunks = split_text(OVERFLOW, chunk_size=200, overlap=64)
    assert chunks, "parca uretilmedi"
    assert max(len(chunk) for chunk in chunks) <= 200, [len(c) for c in chunks]
    # Metin kaybolmamali: her cumle en az bir parcada tam olarak bulunur.
    for sentence in split_sentences(OVERFLOW):
        assert any(sentence in chunk for chunk in chunks), sentence


def test_no_chunk_including_its_context_prefix_exceeds_chunk_size() -> None:
    """BUG-rag-1 (baglamli): onek + govde her zaman chunk_size icinde kalir."""
    rows = [
        {"title": "Taşma", "section": "Test", "text": OVERFLOW},
        {"title": "Kısa başlık", "section": "Bölüm", "text": "Kısa bir cümle. " * 60},
    ]
    for context_fields in ([], ["title", "section"]):
        chunks = build_chunks(
            rows,
            text_field="text",
            chunk_size=200,
            overlap=64,
            context_fields=context_fields,
        )
        assert max(len(chunk.text) for chunk in chunks) <= 200, [len(c.text) for c in chunks]


def test_context_prefix_with_high_overlap_does_not_explode() -> None:
    """BUG-rag-2: 60 kar. baslik + 160/100 ile 2400 karakterden 2400 parca cikiyordu."""
    # 2400 karakter, cumle siniri yok; tekrarsiz ki kapsama konumdan olculebilsin.
    text = "".join(f"kelime{i:04d}" for i in range(240))
    rows = [{"title": "T" * 60, "text": text}]
    chunks = build_chunks(
        rows, text_field="text", chunk_size=160, overlap=100, context_fields=["title"]
    )
    assert len(chunks) <= len(text) // 10, len(chunks)
    assert max(len(chunk.text) for chunk in chunks) <= 160
    # Metin kaybolmaz: govdeler ardisik olarak tum metni kapsar.
    covered = 0
    for chunk in chunks:
        body = chunk.body or ""
        start = text.find(body, max(0, covered - len(body)))
        assert start != -1 and start <= covered, (start, covered)
        covered = max(covered, start + len(body))
    assert covered == len(text)


def test_clamped_overlap_is_reported_by_the_preview() -> None:
    """BUG-rag-2: kirpilan cakisma sessiz kalmaz; onizleme gercek degeri bildirir."""
    result = preview_chunks(
        [{"title": "T" * 60, "text": "kelime" * 400}],
        text_field="text",
        chunk_size=160,
        chunk_overlap=100,
        sample_rows=10,
        preview_chunks=3,
        context_fields=["title"],
    )
    assert result["effective_overlap_min"] < 100
    assert "overlap_clamped_by_context" in result["warnings"]
    codes = {item["code"] for item in result["warning_details"]}
    assert "overlap_clamped_by_context" in codes


def test_overlap_is_not_clamped_without_context() -> None:
    """Baglam yokken davranis degismez: kullanicinin cakismasi aynen uygulanir."""
    result = preview_chunks(
        [{"text": "kelime" * 400}],
        text_field="text",
        chunk_size=160,
        chunk_overlap=100,
        sample_rows=10,
        preview_chunks=3,
    )
    assert result["effective_overlap_min"] == 100
    assert "overlap_clamped_by_context" not in result["warnings"]


def test_character_split_has_no_redundant_tail_window() -> None:
    """BUG-rag-3: 700 kar. blok, 200/64 -> son 20 kar. oncekinin tamamen icindeydi."""
    blob = " ".join(f"öğe{i} çalışma günlüğü kaydı" for i in range(40))[:700].strip()
    chunks = split_text(blob, chunk_size=200, overlap=64)
    step = 200 - 64
    for position, chunk in enumerate(chunks):
        assert chunk == blob[position * step : position * step + 200]
    assert chunks[-1] == blob[-len(chunks[-1]) :], "son pencere metnin sonuna ulasmali"
    redundant = [b for a, b in pairwise(chunks) if b in a]
    assert not redundant, [len(c) for c in chunks]


def test_single_letter_initials_and_titles_do_not_end_a_sentence() -> None:
    """BUG-rag-4: 'Prof. A. Öztürk' cumle sonu sayiliyordu (yorum aksini vaat ediyordu)."""
    text = (
        "Karar kısa sürede açıklandı. Gerekçeli kararın tamamı dairenin kıdemli "
        "üyesi Prof. A. Öztürk tarafından kaleme alındı."
    )
    chunks = split_text(text, chunk_size=100, overlap=0)
    assert any("Prof. A. Öztürk tarafından" in chunk for chunk in chunks), chunks
    assert split_sentences("Dr. B. Yılmaz geldi. Toplantı başladı.") == [
        "Dr. B. Yılmaz geldi.",
        "Toplantı başladı.",
    ]


def test_real_sentence_ends_are_still_boundaries() -> None:
    """Istisnalar gercek cumle sonlarini yutmamali."""
    assert split_sentences("Hava güzeldi. Ali eve döndü! Neden? Bilmiyorum.") == [
        "Hava güzeldi.",
        "Ali eve döndü!",
        "Neden?",
        "Bilmiyorum.",
    ]
    # Paragraf siniri her zaman siniridir, kisaltmadan sonra bile.
    assert split_sentences("Baslik Prof.\n\nGovde burada.") == ["Baslik Prof.", "Govde burada."]


def _context_rows() -> list[dict[str, str]]:
    short = " ".join(f"Kısa {i}. cümle burada." for i in range(30))
    return [
        {"title": "Çay Tarımı", "section": "Tarım", "text": short},
        {"title": "Işık", "section": "Fizik", "text": short},
        {"title": "Ankara", "section": "Coğrafya", "text": "Tek cümlelik kısa belge."},
    ]


def _real_within_document_ratio(chunks: list) -> float:
    boundaries = shared = 0
    for previous, following in pairwise(chunks):
        if previous.source_row != following.source_row:
            continue
        boundaries += 1
        a, b = previous.body, following.body
        shared += int(any(a.endswith(b[:n]) for n in range(12, min(len(a), len(b)) + 1)))
    return shared / boundaries


def test_overlap_ratio_counts_only_within_document_boundaries_and_skips_the_prefix() -> None:
    """BUG-rag-13: belge sinirlari ve baglam oneki orani yapay olarak dusuruyordu."""
    rows = _context_rows()
    settings = {"text_field": "text", "chunk_size": 200, "context_fields": ["title", "section"]}
    chunks = build_chunks(rows, overlap=64, **settings)  # type: ignore[arg-type]
    real = _real_within_document_ratio(chunks)
    assert real > 0.5, "test verisi gercek cakisma uretmeli"

    result = preview_chunks(rows, chunk_overlap=64, sample_rows=10, preview_chunks=3, **settings)  # type: ignore[arg-type]
    assert abs(result["overlap_effective_ratio"] - real) < 0.05, (
        result["overlap_effective_ratio"],
        real,
    )
    assert "overlap_ineffective" not in result["warnings"]


def test_preview_warnings_carry_a_human_readable_message() -> None:
    """BUG-rag-12 (backend payi): her uyari kodunun okunabilir bir aciklamasi var."""
    long_sentences = " ".join(
        f"Bu cumle oldukca uzundur ve {i} numarali ornegi olusturur burada." for i in range(8)
    )
    result = preview_chunks(
        [{"text": long_sentences}],
        text_field="text",
        chunk_size=120,
        chunk_overlap=8,
        sample_rows=10,
        preview_chunks=3,
    )
    assert "overlap_ineffective" in result["warnings"]
    details = {item["code"]: item["message"] for item in result["warning_details"]}
    assert set(details) == set(result["warnings"])
    assert all(message.strip() for message in details.values())


def test_every_preview_warning_code_has_a_message() -> None:
    """Yeni bir uyari kodu eklenip aciklamasi unutulursa ham anahtar gorunur."""
    import inspect
    import re

    from app.services import rag

    source = inspect.getsource(rag.preview_chunks)
    emitted = set(re.findall(r'warnings\.append\("(\w+)"\)', source))
    assert emitted, "uyari kodu bulunamadi"
    assert emitted <= set(rag.PREVIEW_WARNING_MESSAGES), emitted - set(rag.PREVIEW_WARNING_MESSAGES)
