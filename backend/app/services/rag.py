"""Retrieval degerlendirmesi (ADR-0012).

Yanitladigi soru: *"Ince ayarladigim gomme modeli, taban modele gore bu
korpusta gercekten daha iyi getiriyor mu?"*

Kapsam disi: sohbet, uretim, canli sorgu servisi. Platform serving yapmaz.

Metrikler `metrics_compute` ile ayni ilkeye uyar: sunucuda hesaplanir ve
tek dogruluk kaynagindan gelir.
"""

from __future__ import annotations

import math
import re
import uuid
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy import text as sql_text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.rag import (
    MAX_EMBEDDING_DIM,
    RagChunk,
    RagCorpus,
    RagEmbedding,
    RagEvaluation,
    RagIndex,
    RagQuerySet,
)

log = get_logger(__name__)

# Kaba token tahmini: Turkce/Ingilizce karisik metinde ~4 karakter/token.
CHARS_PER_TOKEN = 4


# --- Parcalama ---------------------------------------------------------------


@dataclass(slots=True)
class Chunk:
    ordinal: int
    # Gommeye ve anahtar kelime aramasina GIDEN metin: baglam + govde.
    text: str
    source_row: int | None
    token_estimate: int
    # Baglam ve govde ayrica tutulur: arayuz hangisinin eklendigini
    # gosterebilsin ve kullanici neyin gommeye gittigini gorebilsin.
    context: str | None = None
    body: str | None = None
    # Bu parcanin satirinda GERCEKTEN uygulanan cakisma butcesi. Baglam
    # oneki parca butcesini daraltinca istenen cakisma kirpilabilir
    # (bkz. `effective_overlap`); onizleme bunu kullaniciya bildirir.
    effective_overlap: int = 0


# Cumle siniri ADAYI. Iki tuzak acikca disarida birakilir:
#
#   - Sira sayilari: "3. madde", "2024. yilinda", "Bu 2. cumledir".
#     Nokta bir rakamdan sonra gelip kucuk harfle devam ediyorsa cumle
#     bitmemistir. Olculdu: bu kural olmadan "Bu oldukca uzun bir 2."
#     ve "cumledir ve devam eder." ayri cumle sayiliyordu, yani parcalar
#     TAM CUMLE SINIRINDA degil cumle ORTASINDA kesiliyordu.
#   - Kisaltmalar ve ad basharfleri: "Prof. A. Ozturk", "II. Dunya".
#     Bunlar regex ile degil `_ends_with_abbreviation` ile elenir; Python
#     `re` degisken genislikte geriye bakisa izin vermez. Onceki surumde
#     bu istisna yalnizca yorumda vardi ve "Prof. A." | "Ozturk" diye
#     bolunuyordu (BUG-rag-4).
#
# Paragraf sinirlari (bos satir) her zaman siniridir.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?![a-z\u00e7\u011f\u0131\u00f6\u015f\u00fc])|\n{2,}")

# Noktayla bitip cumleyi BITIRMEYEN kelimeler: unvanlar ve adresleme
# kisaltmalari (arkalarindan hep bir ad veya sayi gelir). Cumle sonunda
# da sik gecenler ("vb.", "vs.") bilincli olarak listede YOK: onlari
# kisaltma saymak iki cumleyi birlestirirdi.
_ABBREVIATIONS = frozenset(
    {
        "prof",
        "dr",
        "do\u00e7",
        "doc",
        "yrd",
        "\u00f6\u011fr",
        "ogr",
        "g\u00f6r",
        "gor",
        "uzm",
        "op",
        "av",
        "sn",
        "mr",
        "mrs",
        "ms",
        "st",
        "jr",
        "sr",
        "no",
        "nr",
        "bkz",
        "\u00f6rn",
        "orn",
    }
)
_ROMAN_ORDINAL = re.compile(r"^[IVX]{2,5}$")
_LEADING_PUNCTUATION = "([{\"'\u201c\u2018\u00ab"


def _ends_with_abbreviation(text: str) -> bool:
    """Metin bir kisaltma veya basharfle mi bitiyor ("... Prof.", "... A.")?"""
    if not text.endswith("."):
        return False
    parts = text.rsplit(None, 1)
    word = parts[-1].rstrip(".").lstrip(_LEADING_PUNCTUATION)
    if not word:
        return False
    # Tek buyuk harf: ad basharfi ("A. Yilmaz", "J. R. R. Tolkien").
    if len(word) == 1:
        return word.isalpha() and word.isupper()
    # Roma rakamiyla sira sayisi: "II. Dunya Savasi", "XIV. Louis".
    if _ROMAN_ORDINAL.match(word):
        return True
    return word.casefold() in _ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Metni cumlelere (ve paragraflara) boler.

    Kisaltmadan sonraki nokta sinir sayilmaz; paragraf siniri (iki satir
    sonu) ise kisaltmadan sonra bile siniridir.
    """
    pieces: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        before = text[start : match.start()]
        if match.group().count("\n") < 2 and _ends_with_abbreviation(before):
            continue
        if before.strip():
            pieces.append(before.strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def _split_characters(piece: str, *, chunk_size: int, overlap: int) -> list[str]:
    """Cumle siniri olmayan blogu kayan pencereyle boler.

    Son pencere metnin sonuna ulasinca durulur. Onceki surum `range`
    adimiyla ilerliyordu ve oncekinin TAMAMEN icinde kalan kisa bir kuyruk
    parcasi uretiyordu (700 kar., 200/64 -> [..., 156, 20]): indekste
    yinelenen, anlamsiz bir parca (BUG-rag-3).
    """
    step = max(1, chunk_size - overlap)
    windows: list[str] = []
    start = 0
    while True:
        windows.append(piece[start : start + chunk_size])
        if start + chunk_size >= len(piece):
            return windows
        start += step


def split_text(text: str, *, chunk_size: int, overlap: int) -> list[str]:
    """Metni cakisan parcalara boler.

    Cumle sinirlari tercih edilir: bir cumlenin ortasindan bolmek, o
    parcanin gommesini anlamsizlastirir. Cumle siniri bulunamayan cok uzun
    bloklar karakter sayisina gore bolunur.

    Degismez: hicbir parca `chunk_size`'i asmaz.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    pieces = split_sentences(cleaned)
    chunks: list[str] = []
    # Icinde bulundugumuz parcayi olusturan CUMLELER ayrica tutulur:
    # cakismayi karakter dilimi yerine tam cumle olarak tasiyabilmek icin.
    current: list[str] = []

    def joined(items: list[str]) -> str:
        return " ".join(items).strip()

    for piece in pieces:
        # Tek basina sigmayan parca: karakter bazinda bolunur. Burada
        # cumle siniri yoktur, yapilacak baska bir sey yok.
        if len(piece) > chunk_size:
            if current:
                chunks.append(joined(current))
                current = []
            chunks.extend(_split_characters(piece, chunk_size=chunk_size, overlap=overlap))
            continue

        candidate = joined([*current, piece])
        if len(candidate) <= chunk_size:
            current = [*current, piece]
            continue

        chunks.append(joined(current))
        carried = _overlap_sentences(current, overlap)
        # Tasinan cumleler + yeni cumle de butceye sigmali. Onceki surum
        # bunu denetlemiyordu: 200/64 ile 211 karakterlik parca cikiyordu
        # (BUG-rag-1). Sigmayan en eski tasinan cumle birakilir; yeni
        # cumle tek basina zaten sigar (yukarida denetlendi).
        while carried and len(joined([*carried, piece])) > chunk_size:
            carried = carried[1:]
        current = [*carried, piece]

    if current:
        chunks.append(joined(current))
    return chunks


def _overlap_sentences(sentences: list[str], overlap: int) -> list[str]:
    """Cakisma icin tasinacak SON CUMLELER.

    Once ham karakter dilimi (`current[-overlap:]`) tasiniyordu; olculdu,
    bir sonraki parca "uzde 60'i gecerse..." gibi kelime ortasindan
    basliyordu. Bu hem okunmaz hem de gommeyi bozar: parcanin ilk
    token'lari anlamsiz bir kirik oluyor.

    Kural: sigan son cumleler tam olarak tasinir. Tek bir cumle bile
    sigmiyorsa cakisma yapilmaz - yarim cumle tasimaktansa hic tasimamak
    yeglenir.
    """
    if overlap <= 0 or not sentences:
        return []
    carried: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        # +1: cumleler arasindaki bosluk.
        needed = len(sentence) + (1 if carried else 0)
        if total + needed > overlap:
            break
        carried.insert(0, sentence)
        total += needed
    return carried


# Baglam oneki bu orani gecemez: onek parca butcesinden yer yer, ve cok
# uzun bir baslik icerige hic yer birakmaz.
MAX_CONTEXT_RATIO = 0.4

# Baslik, belgenin ilk satirindan turetilir. Bundan uzun bir ilk satir
# baslik degil, paragrafin kendisidir.
MAX_HEADING_CHARS = 200


def derive_heading(text: str) -> str:
    """Belgenin ilk satirini baslik olarak alir.

    Cogu veri setinde ayri bir `title` alani YOKTUR; duz metinde baslik
    ilk satirdir. Bu, ozel alan gerektirmeden her veri setinde calisan
    tek baglam kaynagidir.

    Ilk satir cok uzunsa baslik degildir (paragrafin kendisidir) ve bos
    doner: yanlis bir baglam eklemektense hic eklememek yeglenir.
    """
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        return stripped if len(stripped) <= MAX_HEADING_CHARS else ""
    return ""


def build_context(
    row: dict[str, Any],
    *,
    context_fields: list[str],
    from_heading: bool,
    text: str,
    limit: int,
) -> str:
    """Parcanin tasiyacagi ust baglam.

    Kaynaklar sirayla birlestirilir: once acik alanlar (`title`,
    `section`, `source`...), sonra istendiyse belgenin ilk satiri.
    Butcesi asildiginda KESILMEZ, son parca atilir - yarim bir baslik
    yaniltir.
    """
    parts: list[str] = []
    for name in context_fields:
        value = row.get(name)
        if value is None:
            continue
        cleaned = " ".join(str(value).split())
        if cleaned:
            parts.append(cleaned)
    if from_heading:
        heading = derive_heading(text)
        # Acik alanlardan biri zaten basligi tasiyorsa tekrar edilmez.
        if heading and not any(heading in part for part in parts):
            parts.append(heading)

    context = ""
    for part in parts:
        candidate = f"{context} {CONTEXT_SEPARATOR} {part}".strip() if context else part
        if len(candidate) > limit:
            break
        context = candidate
    return context


# Baglam ile icerik arasindaki ayirac. Gomme modeli icin notr, insan icin
# okunakli ve anahtar kelime aramasinda kendi basina eslesmeyen bir isaret.
CONTEXT_SEPARATOR = "\u00b7"
CONTEXT_JOIN = "\n"


def effective_overlap(overlap: int, *, budget: int, chunk_size: int) -> int:
    """Baglam oneki parca butcesini daralttiginda uygulanacak cakisma.

    Onek, govdenin butcesini `chunk_size - len(onek)`'e dusurur; cakisma
    kirpilmazsa butce cakismanin altina inebilir ve karakter bolmenin
    adimi 1 karaktere iner: 60 kar. baslik + 160/100 ile 2400 karakterden
    2400 parca cikiyordu (BUG-rag-2). Daralan butcede cakisma butcenin
    yarisiyla sinirlanir; boylece her pencere en az yarim butce ilerler.

    Onek yoksa (butce daralmamissa) kullanicinin degeri AYNEN uygulanir.
    """
    if budget >= chunk_size:
        return overlap
    return min(overlap, budget // 2)


def build_chunks(
    rows: list[dict[str, Any]],
    *,
    text_field: str,
    chunk_size: int,
    overlap: int,
    context_fields: list[str] | None = None,
    context_from_heading: bool = False,
) -> list[Chunk]:
    """Satirlari parcalara boler ve istendiyse ust baglami her parcaya ekler.

    Bir parca tek basina alindiginda hangi belgeden geldigi kaybolur:
    "Azaltma: Etkilenen modulu devre disi birakin" satiri HANGI zafiyetten
    soz ettigini soylemez. Olculdu: guvenlik korpusunda parcalarin %51'i
    baslik kimligini kaybediyordu.

    Onek parca butcesinden YER YER: icerik payi `chunk_size - len(onek)`
    olur. Aksi halde yapilandirilan boyut sessizce asilirdi. Degismez:
    onek dahil hicbir parca `chunk_size`'i asmaz.
    """
    fields = list(context_fields or [])
    chunks: list[Chunk] = []
    ordinal = 0
    for row_index, row in enumerate(rows):
        raw = row.get(text_field)
        if not isinstance(raw, str):
            continue

        context = build_context(
            row,
            context_fields=fields,
            from_heading=context_from_heading,
            text=raw,
            limit=int(chunk_size * MAX_CONTEXT_RATIO),
        )
        prefix = f"{context}{CONTEXT_JOIN}" if context else ""
        budget = max(CHARS_PER_TOKEN, chunk_size - len(prefix))
        row_overlap = effective_overlap(overlap, budget=budget, chunk_size=chunk_size)

        for piece in split_text(raw, chunk_size=budget, overlap=row_overlap):
            # Ilk parca zaten baslikla basliyorsa tekrar eklenmez.
            text = piece if not context or piece.startswith(context) else f"{prefix}{piece}"
            chunks.append(
                Chunk(
                    ordinal=ordinal,
                    text=text,
                    source_row=row_index,
                    token_estimate=max(1, len(text) // CHARS_PER_TOKEN),
                    context=context or None,
                    body=piece,
                    effective_overlap=row_overlap,
                )
            )
            ordinal += 1
    return chunks


# --- Metrikler ---------------------------------------------------------------


@dataclass(slots=True)
class QueryOutcome:
    query: str
    relevant: set[int]
    retrieved: list[int]
    scores: list[float] = field(default_factory=list)


# Her degerlendirmede raporlanan kesim noktalari (top_k'nin kendisine ek).
# @10 yaygin karsilastirma noktasidir; top_k 20 veya 100 iken de bulunmali.
METRIC_K_VALUES = (1, 3, 5, 10)


def metric_k_values(top_k: int) -> list[int]:
    """Raporlanacak k degerleri: yalnizca GETIRILEN siralar (k <= top_k).

    Onceki surum `{1, 3, 5, top_k}` kullaniyordu: top_k=2 iken recall@5 ve
    precision@5 (= bulunan / 5) getirilmemis siralari olculmus gibi
    raporluyordu (BUG-rag-6); top_k=20/100 iken ise @10 hic yoktu.
    """
    return sorted({k for k in (*METRIC_K_VALUES, top_k) if 1 <= k <= top_k})


def _dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(position + 1) for position, gain in enumerate(gains, start=1))


def retrieval_metrics(outcomes: list[QueryOutcome], k_values: list[int]) -> dict[str, float]:
    """recall@k, precision@k, MRR@k, nDCG@k ve hit-rate@k.

    Ilgili belgesi olmayan sorgular ATLANIR: onlar icin recall tanimsizdir
    ve sifir saymak ortalamayi haksizca dusurur.
    """
    usable = [o for o in outcomes if o.relevant]
    if not usable:
        return {}

    results: dict[str, float] = {"evaluated_queries": float(len(usable))}
    for k in sorted(set(k_values)):
        recalls, precisions, reciprocals, ndcgs, hits = [], [], [], [], []
        for outcome in usable:
            top = outcome.retrieved[:k]
            found = [ordinal for ordinal in top if ordinal in outcome.relevant]
            recalls.append(len(found) / len(outcome.relevant))
            precisions.append(len(found) / k if k else 0.0)
            hits.append(1.0 if found else 0.0)

            rank = next(
                (
                    index
                    for index, ordinal in enumerate(top, start=1)
                    if ordinal in outcome.relevant
                ),
                None,
            )
            reciprocals.append(1.0 / rank if rank else 0.0)

            gains = [1.0 if ordinal in outcome.relevant else 0.0 for ordinal in top]
            ideal = [1.0] * min(k, len(outcome.relevant))
            denominator = _dcg(ideal)
            ndcgs.append(_dcg(gains) / denominator if denominator else 0.0)

        count = len(usable)
        results[f"recall@{k}"] = round(sum(recalls) / count, 6)
        results[f"precision@{k}"] = round(sum(precisions) / count, 6)
        results[f"mrr@{k}"] = round(sum(reciprocals) / count, 6)
        results[f"ndcg@{k}"] = round(sum(ndcgs) / count, 6)
        results[f"hit_rate@{k}"] = round(sum(hits) / count, 6)
    return results


# Uctan uca olcumun karsilastirilan yanit puanlari (ikisi de buyuk = iyi).
# Gecikme ve token sayisi oturumun motoruna baglidir; burada karsilastirilmaz.
ANSWER_COMPARED = (
    "answer_rouge_l",
    "answer_exact_match",
    "answer_rouge_l_normalized",
    "answer_exact_match_normalized",
)


def comparable_metrics(results: dict[str, Any]) -> dict[str, float]:
    """Karsilastirilabilir sayilar: getirme metrikleri + (varsa) yanit puanlari.

    `results_json` uctan uca olcumde ic ice bir `answers` blogu tasir; sayi
    olmayan degerler karsilastirmaya girmez.
    """
    flat = {
        key: float(value)
        for key, value in results.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }
    answers = results.get("answers")
    if isinstance(answers, dict):
        for key in ANSWER_COMPARED:
            value = answers.get(key)
            if isinstance(value, int | float) and not isinstance(value, bool):
                flat[key] = float(value)
    return flat


def compare_metrics(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, dict[str, float]]:
    """Iki olcumun farki. Yalnizca IKISINDE de bulunan (sayisal) metrikler."""
    base_values = comparable_metrics(baseline)
    comparison: dict[str, dict[str, float]] = {}
    for key, value in comparable_metrics(candidate).items():
        if key == "evaluated_queries" or key not in base_values:
            continue
        reference = base_values[key]
        comparison[key] = {
            "baseline": round(reference, 6),
            "candidate": round(value, 6),
            "delta": round(value - reference, 6),
            "relative": round((value - reference) / reference, 6) if reference else 0.0,
        }
    return comparison


# --- Parcalama onizlemesi ----------------------------------------------------


def measure_document_overlap(chunks: list[Chunk]) -> tuple[float, int]:
    """Ardisik parcalarin kacinda cakisma GERCEKTEN uygulanmis: (oran, belge ici sinir).

    Cakisma tam cumle tasir; yapilandirilan deger tipik cumle boyundan
    kucukse hicbir cumle sigmaz ve cakisma sessizce devre disi kalir.

    Iki duzeltme (BUG-rag-13):
      - Yalnizca AYNI belgenin ardisik parcalari sayilir. Iki belge
        arasindaki sinirda cakisma zaten olamaz; onlari "cakismasiz" saymak
        kisa belgeli korpuslarda orani yapay olarak sifira ceker.
      - Baglam oneki degil GOVDE karsilastirilir. Sonraki parca onekle
        basladigi icin onceki parcanin sonuyla hic eslesmez; baglamli
        korpusta gercek oran 0.75 iken 0.04 olculuyordu.
    """
    boundaries = shared = 0
    for previous, following in pairwise(chunks):
        if previous.source_row != following.source_row:
            continue
        boundaries += 1
        if _shared_boundary(previous.body or previous.text, following.body or following.text):
            shared += 1
    if not boundaries:
        return 0.0, 0
    return round(shared / boundaries, 4), boundaries


# Bu uzunluktan kisa ortak dizeler rastlanti olabilir.
_MIN_OVERLAP_CHARS = 12


def _shared_boundary(previous: str, following: str) -> bool:
    """Sonraki parca, oncekinin SONUYLA ayni metinle mi basliyor?

    Konum karsilastirilir, icerik aranmaz: "su cumle korpusta baska bir
    yerde de geciyor" durumu cakisma sayilmamali. Onceki surum
    `head in previous` diyordu ve tekrarli metinlerde cakisma YOKKEN
    bile 0.67 raporluyordu.
    """
    previous, following = previous.strip(), following.strip()
    limit = min(len(previous), len(following))
    for length in range(limit, _MIN_OVERLAP_CHARS - 1, -1):
        if previous.endswith(following[:length]):
            return True
    return False


def preview_chunks(
    rows: list[dict[str, Any]],
    *,
    text_field: str,
    chunk_size: int,
    chunk_overlap: int,
    sample_rows: int,
    preview_chunks: int,
    context_fields: list[str] | None = None,
    context_from_heading: bool = False,
) -> dict[str, Any]:
    """Korpus OLUSTURMADAN parcalama ayarlarinin sonucunu hesaplar.

    Parcalama geri alinamaz bir karardir: korpus bir kez kurulduktan sonra
    gomme uretilir ve degerlendirme ona baglanir. Ayarlari kor secmek yerine
    burada denenebilir.

    Buyuk veri setinde tum satirlari parcalamak onizlemeyi yavaslatir; bu
    yuzden ilk `sample_rows` satir islenir ve toplam TAHMIN olarak bildirilir.
    Ornek tum veri setini kapsiyorsa sayi kesindir ve `is_estimate` false olur.
    """
    if chunk_overlap >= chunk_size:
        raise ValidationError(
            "Cakisma, parca boyutundan kucuk olmalidir.", code="invalid_chunk_overlap"
        )

    total_rows = len(rows)
    sample = rows[:sample_rows]
    chunks = build_chunks(
        sample,
        text_field=text_field,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
        context_fields=context_fields,
        context_from_heading=context_from_heading,
    )

    missing = sum(1 for row in sample if not isinstance(row.get(text_field), str))
    # Alan adlari ilk satirlardan toplanir: kullanici yanlis alan sectiyse
    # dogrusunu gormeden duzeltemez.
    fields: list[str] = []
    for row in sample[:50]:
        for key in row:
            if key not in fields:
                fields.append(key)

    lengths = [len(chunk.text) for chunk in chunks]
    is_estimate = total_rows > len(sample)
    estimated_total = (
        round(len(chunks) / len(sample) * total_rows) if sample and is_estimate else len(chunks)
    )

    overlap_ratio, overlap_boundaries = measure_document_overlap(chunks)
    # Baglam oneki butceyi daraltinca kirpilan cakisma (BUG-rag-2).
    # Kirpilma sessiz kalmaz: en kucuk uygulanan deger bildirilir.
    applied_overlap = min((chunk.effective_overlap for chunk in chunks), default=chunk_overlap)

    # Baglam parcanin ne kadarini kapliyor. Ayni onek cok sayida parcada
    # tekrarlandiginda o parcalarin gommeleri birbirine yakinsar ve model
    # hangisinin daha ilgili oldugunu ayirt edemez ("baglam seyrelmesi").
    # Olculdu: guvenlik korpusunda baslik eklemek anlamsal nDCG'yi
    # 0.166'dan 0.067'ye dusurdu; anahtar kelime tarafi degismedi.
    context_requested = bool(context_fields) or context_from_heading
    context_lengths = [len(chunk.context or "") for chunk in chunks if chunk.context]
    context_ratio = (
        round(sum(context_lengths) / sum(len(chunk.text) for chunk in chunks), 4)
        if context_lengths and chunks
        else 0.0
    )

    warnings: list[str] = []
    if missing == len(sample) and sample:
        warnings.append("text_field_not_found")
    elif missing:
        warnings.append("text_field_missing_in_some_rows")
    if not chunks:
        warnings.append("no_chunks")
    if chunk_overlap and chunk_overlap > chunk_size // 2:
        # Yuksek cakisma indeks boyutunu ve gomme maliyetini katlar.
        warnings.append("overlap_over_half")
    if context_requested and chunks and not context_lengths:
        # Istendi ama hicbir parcaya eklenemedi: ya alanlar bos ya da
        # baglam parca butcesine sigmiyor. Sessiz kalmak, kullanicinin
        # "ekledim" sanmasina yol acar.
        warnings.append("context_not_applied")
    if context_ratio > 0.3:
        warnings.append("context_dominates")
    if chunk_overlap and applied_overlap < chunk_overlap:
        warnings.append("overlap_clamped_by_context")
    if chunk_overlap and overlap_boundaries and overlap_ratio < 0.2:
        # Cakisma istendi ama hemen hic uygulanmadi: tam cumle tasiniyor
        # ve yapilandirilan deger cumlelerden kucuk. Yalnizca belge ICI
        # sinirlar sayilir; tek parcalik belgeler bu uyariyi tetiklemez.
        warnings.append("overlap_ineffective")

    return {
        "total_rows": total_rows,
        "sampled_rows": len(sample),
        "chunks_from_sample": len(chunks),
        "estimated_total_chunks": estimated_total,
        "is_estimate": is_estimate,
        "rows_missing_text_field": missing,
        "overlap_effective_ratio": overlap_ratio,
        "effective_overlap_min": applied_overlap,
        "context_ratio": context_ratio,
        "available_fields": fields[:40],
        "chunk_chars_min": min(lengths) if lengths else 0,
        "chunk_chars_mean": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
        "chunk_chars_max": max(lengths) if lengths else 0,
        "estimated_tokens_per_chunk": (
            max(1, round(sum(lengths) / len(lengths) / CHARS_PER_TOKEN)) if lengths else 0
        ),
        "chunks": [
            {
                "ordinal": chunk.ordinal,
                "text": chunk.text,
                "source_row": chunk.source_row,
                "token_estimate": chunk.token_estimate,
                "context": chunk.context,
            }
            for chunk in chunks[:preview_chunks]
        ],
        "warnings": warnings,
        "warning_details": [
            {
                "code": code,
                "message": PREVIEW_WARNING_MESSAGES.get(code, code).format(
                    overlap=chunk_overlap,
                    applied=applied_overlap,
                    percent=round(overlap_ratio * 100),
                ),
            }
            for code in warnings
        ],
    }


# Onizleme uyarilarinin okunabilir aciklamasi. Arayuz `warnings` kodunu
# ceviri anahtari olarak kullanir; ceviri eksikse ham anahtar yerine bu
# metin gosterilebilir (BUG-rag-12'nin backend payi).
PREVIEW_WARNING_MESSAGES: dict[str, str] = {
    "text_field_not_found": (
        "Secilen metin alani hicbir satirda yok; mevcut alanlardan birini secin."
    ),
    "text_field_missing_in_some_rows": (
        "Bazi satirlarda metin alani yok veya metin degil; bu satirlar atlanir."
    ),
    "no_chunks": "Bu ayarlarla hicbir parca uretilmedi.",
    "overlap_over_half": (
        "Cakisma ({overlap}) parca boyutunun yarisini asiyor; indeks boyutu ve gomme "
        "maliyeti katlanir."
    ),
    "context_not_applied": (
        "Baglam istendi ama hicbir parcaya eklenemedi: alanlar bos ya da baglam parca "
        "butcesinin %40'ina sigmiyor."
    ),
    "context_dominates": (
        "Baglam oneki parca metninin %30'undan fazlasini kapliyor; gommeler birbirine "
        "yakinsayabilir."
    ),
    "overlap_clamped_by_context": (
        "Baglam oneki parca butcesini daralttigi icin cakisma {overlap} yerine en az "
        "{applied} karakter olarak uygulandi."
    ),
    "overlap_ineffective": (
        "Cakisma tam cumle tasir; belge ici sinirlarin yalnizca %{percent} kadarinda "
        "uygulandi. Cumleler cakisma degerinden uzun."
    ),
}


# --- Korpus islemleri --------------------------------------------------------


async def create_corpus(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    name: str,
    description: str | None,
    rows: list[dict[str, Any]],
    text_field: str,
    chunk_size: int,
    chunk_overlap: int,
    context_fields: list[str] | None,
    context_from_heading: bool,
    source_dataset_version_id: uuid.UUID | None,
    user_id: uuid.UUID | None,
) -> RagCorpus:
    if chunk_overlap >= chunk_size:
        raise ValidationError(
            "Cakisma, parca boyutundan kucuk olmalidir.", code="invalid_chunk_overlap"
        )

    duplicate = (
        await session.execute(
            select(RagCorpus).where(RagCorpus.project_id == project_id, RagCorpus.name == name)
        )
    ).scalar_one_or_none()
    if duplicate is not None:
        raise ConflictError("Bu adda bir korpus zaten var.", code="corpus_exists")

    chunks = build_chunks(
        rows,
        text_field=text_field,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
        context_fields=context_fields,
        context_from_heading=context_from_heading,
    )
    if not chunks:
        raise ValidationError(
            f"'{text_field}' alanindan hicbir metin cikarilamadi.",
            code="empty_corpus",
            detail={"text_field": text_field, "rows": len(rows)},
        )

    corpus = RagCorpus(
        project_id=project_id,
        name=name,
        description=description,
        source_dataset_version_id=source_dataset_version_id,
        text_field=text_field,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        context_fields=list(context_fields or []),
        context_from_heading=context_from_heading,
        chunk_count=len(chunks),
        created_by_id=user_id,
    )
    session.add(corpus)
    await session.flush()

    session.add_all(
        [
            RagChunk(
                corpus_id=corpus.id,
                ordinal=chunk.ordinal,
                text=chunk.text,
                source_row=chunk.source_row,
                token_estimate=chunk.token_estimate,
                context=chunk.context,
            )
            for chunk in chunks
        ]
    )
    await session.flush()
    log.info("rag.corpus_created", corpus=str(corpus.id), chunks=len(chunks))
    return corpus


async def get_corpus(session: AsyncSession, corpus_id: uuid.UUID) -> RagCorpus:
    corpus = (
        await session.execute(select(RagCorpus).where(RagCorpus.id == corpus_id))
    ).scalar_one_or_none()
    if corpus is None:
        raise NotFoundError("Korpus bulunamadi.")
    return corpus


async def count_corpus_dependents(session: AsyncSession, corpus_id: uuid.UUID) -> dict[str, int]:
    """Korpus silinirse cascade ile gidecek kayitlarin sayisi.

    Onay ekraninda ve denetim kaydinda "neyi kaybediyorum" sorusunun
    yanitidir. Sayilar silmeden ONCE okunur; sonra okunsa hepsi sifir
    cikardi.
    """
    chunk_count = int(
        (
            await session.execute(
                select(func.count(RagChunk.id)).where(RagChunk.corpus_id == corpus_id)
            )
        ).scalar_one()
    )
    index_ids = list(
        (
            await session.execute(select(RagIndex.id).where(RagIndex.corpus_id == corpus_id))
        ).scalars()
    )
    # Sorgu kumeleri de cascade ile gider ve elle hazirlanan ilgi etiketleridir
    # (RAG'in en zahmetli adimi); eskiden denetim kaydindaki sayimda yoktu.
    query_set_count = int(
        (
            await session.execute(
                select(func.count(RagQuerySet.id)).where(RagQuerySet.corpus_id == corpus_id)
            )
        ).scalar_one()
    )
    evaluation_count = 0
    embedding_count = 0
    if index_ids:
        evaluation_count = int(
            (
                await session.execute(
                    select(func.count(RagEvaluation.id)).where(
                        RagEvaluation.index_id.in_(index_ids)
                    )
                )
            ).scalar_one()
        )
        embedding_count = int(
            (
                await session.execute(
                    select(func.count(RagEmbedding.id)).where(RagEmbedding.index_id.in_(index_ids))
                )
            ).scalar_one()
        )
    return {
        "chunks": chunk_count,
        "indexes": len(index_ids),
        "embeddings": embedding_count,
        "evaluations": evaluation_count,
        "query_sets": query_set_count,
    }


async def purge_corpus_artifacts(session: AsyncSession, corpus_id: uuid.UUID) -> int:
    """Korpusun indeks/degerlendirme nesnelerini nesne deposundan siler.

    Veritabani satirlari `ON DELETE CASCADE` ile gider; MinIO'daki
    baytlar GITMEZ. Satir gidince o baytlarin sahibi de kaybolur ve
    hicbir sey onlari bir daha aramaz - kalici, gorunmez isgal.
    Silme, silinen seyin TAMAMINI kapsamalidir.
    """
    from app.core.config import settings
    from app.services import storage

    index_ids = list(
        (
            await session.execute(select(RagIndex.id).where(RagIndex.corpus_id == corpus_id))
        ).scalars()
    )
    prefixes = [f"rag/{row}" for row in index_ids]
    if index_ids:
        prefixes += [
            f"rag/{row}"
            for row in (
                await session.execute(
                    select(RagEvaluation.id).where(RagEvaluation.index_id.in_(index_ids))
                )
            ).scalars()
        ]
    removed = 0
    for prefix in prefixes:
        removed += await storage.delete_prefix(settings.s3_bucket_artifacts, prefix)
    return removed


# --- Indeks ------------------------------------------------------------------

# Hugging Face depo kimligi: "kurulus/model". Her parca harf veya rakamla
# baslar; yalnizca harf, rakam, "-", "_", "." icerir (huggingface_hub
# `validate_repo_id` kurallari; ".." ve "--" ayrica reddedilir).
# `org/name` ya da eski tip tek parcali kimlik (`gpt2`, `bert-base-uncased`).
# Bir kimligin YEREL bir dizine cozulmesi ayrica konteynerde engellenir
# (`embed.assert_hub_reference`): bicim denetimi dosya sistemini goremez.
_HF_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")


def validate_model_ref(value: str | None, *, field_name: str) -> None:
    """Kullanicinin verdigi model referansi YALNIZCA bir HF depo kimligi olabilir.

    Onceki surumde `model_ref` serbest bir dizeydi ve bir HOST YOLU
    (`/var/folders/.../wide-1600`) kabul edilip yuklendi (BUG-rag-16):
    worker'in okuyabildigi her dizin (baska projelerin checkpoint'leri,
    `volumes/...`) proje yalitimi disinda yuklenebilirdi. Mutlak/goreli
    yol, "~", "..", URL semasi ("file://", "https://") reddedilir.

    Katalogdaki taban modelin `local_path`'i (yonetici tanimlar) bu
    denetimden gecmez; o yol kullanici girdisi degildir.
    """
    if not value:
        # Bos: referans verilmemis; eksikligi cagiran bildirir
        # (`model_reference_required`).
        return
    # Bosluk dahil hicbir sey kirpilmaz: denetlenen dize, yuklenecek dizedir.
    candidate = value
    if (
        not _HF_REPO_ID.fullmatch(candidate)
        or ".." in candidate
        or "--" in candidate
        or candidate.endswith((".", "-"))
    ):
        raise ValidationError(
            f"'{field_name}' bir Hugging Face depo kimligi olmalidir (ornek: "
            "'intfloat/multilingual-e5-small'). Dosya yolu veya URL kabul edilmez; "
            "yerel modeller katalog uzerinden (base_model_id) kullanilir.",
            code="invalid_model_ref",
            detail={"field": field_name, "value": value[:120]},
        )


MODEL_VERSION_REF_PREFIX = "model-version:"

# Bir model versiyonu RAG'de ancak bu sablonlarin urettigi agirliklarla
# kullanilabilir: gomme icin sentence-transformers modeli, yeniden siralama
# icin cross-encoder. Siniflandirici ya da LoRA adaptoru SentenceTransformer
# ile yuklenemez; eskiden bu ancak konteynerde, belirsiz bir hatayla anlasiliyordu.
MODEL_VERSION_TEMPLATES = {
    "embed": frozenset({"embedding-finetune"}),
    "rerank": frozenset({"cross-encoder-rerank"}),
}


@dataclass(slots=True)
class ModelVersionWeights:
    version_id: uuid.UUID
    checkpoint_prefix: str
    template_key: str
    base_model_ref: str | None


async def model_version_weights(
    session: AsyncSession, version_id: uuid.UUID, *, purpose: str
) -> ModelVersionWeights:
    """RAG'de kullanilacak model versiyonunun agirliklarini cozer (BUG-rag-8).

    Versiyonun agirligi, degerlendirme ve export'ta oldugu gibi, KAYNAK
    checkpoint'in onekidir. Eskiden indeks `model-version:<uuid>`
    referansini oldugu gibi konteynere veriyordu; bunu cozen kod yoktu ve
    gomme betigi onu HF kimligi sanip dusuyordu.

    `purpose`: "embed" (indeks, sorgu gomme) ya da "rerank".
    """
    from app.models.model import BaseModelCatalog, ModelVersion
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun

    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Model versiyonu bulunamadi.")
    checkpoint = (
        (
            await session.execute(
                select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
            )
        ).scalar_one_or_none()
        if version.source_checkpoint_id is not None
        else None
    )
    if checkpoint is None or checkpoint.deleted_at is not None:
        raise ValidationError(
            "Model versiyonunun agirliklari yok: kaynak checkpoint'i kayitli degil "
            "ya da silinmis.",
            code="model_version_weights_missing",
            detail={"model_version_id": str(version_id)},
        )
    job = (
        await session.execute(
            select(TrainingJob)
            .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
            .where(TrainingRun.id == checkpoint.run_id)
        )
    ).scalar_one_or_none()
    template_key = job.template_key if job is not None else ""
    allowed = MODEL_VERSION_TEMPLATES[purpose]
    if template_key not in allowed:
        raise ValidationError(
            f"Bu model versiyonu '{template_key or 'bilinmeyen'}' sablonuyla egitilmis; "
            f"{'gomme' if purpose == 'embed' else 'yeniden siralama'} icin "
            f"{', '.join(sorted(allowed))} sablonuyla egitilmis bir versiyon gerekir.",
            code="model_version_template_mismatch",
            detail={
                "model_version_id": str(version_id),
                "template_key": template_key,
                "allowed": sorted(allowed),
            },
        )
    base_model_ref: str | None = None
    if job is not None and job.base_model_id is not None:
        base_model_ref = (
            await session.execute(
                select(BaseModelCatalog.hf_id).where(BaseModelCatalog.id == job.base_model_id)
            )
        ).scalar_one_or_none()
    return ModelVersionWeights(
        version_id=version_id,
        checkpoint_prefix=checkpoint.s3_prefix.rstrip("/"),
        template_key=template_key,
        base_model_ref=base_model_ref,
    )


def model_version_id_from_ref(model_ref: str) -> uuid.UUID | None:
    """`model-version:<uuid>` referansindan kimligi cikarir; degilse None."""
    if not model_ref.startswith(MODEL_VERSION_REF_PREFIX):
        return None
    try:
        return uuid.UUID(model_ref.removeprefix(MODEL_VERSION_REF_PREFIX))
    except ValueError:
        return None


async def create_index(
    session: AsyncSession,
    *,
    corpus_id: uuid.UUID,
    label: str,
    model_ref: str,
    dimensions: int,
    base_model_id: uuid.UUID | None,
    model_version_id: uuid.UUID | None,
    normalized: bool,
    user_id: uuid.UUID | None,
) -> RagIndex:
    if dimensions <= 0 or dimensions > MAX_EMBEDDING_DIM:
        raise ValidationError(
            f"Gomme boyutu 1 ile {MAX_EMBEDDING_DIM} arasinda olmalidir.",
            code="invalid_dimensions",
        )
    await get_corpus(session, corpus_id)

    duplicate = (
        await session.execute(
            select(RagIndex).where(RagIndex.corpus_id == corpus_id, RagIndex.label == label)
        )
    ).scalar_one_or_none()
    if duplicate is not None:
        raise ConflictError("Bu etiketle bir indeks zaten var.", code="index_exists")

    index = RagIndex(
        corpus_id=corpus_id,
        label=label,
        model_ref=model_ref,
        dimensions=dimensions,
        base_model_id=base_model_id,
        model_version_id=model_version_id,
        normalized=normalized,
        status="pending",
        created_by_id=user_id,
    )
    session.add(index)
    await session.flush()
    return index


async def clear_index(session: AsyncSession, index_id: uuid.UUID) -> None:
    await session.execute(delete(RagEmbedding).where(RagEmbedding.index_id == index_id))


# --- Vektor boyutu -----------------------------------------------------------


def pad_vector(vector: list[float], target: int = MAX_EMBEDDING_DIM) -> list[float]:
    """Vektoru sabit boyuta sifirla doldurur.

    pgvector'un `vector(n)` kolonu TAM olarak n boyut ister; 384 boyutlu
    bir MiniLM vektoru 1536'lik bir kolona dogrudan yazilamaz.

    Sifirla doldurmak kosinus benzerligini **birebir korur**: eklenen
    bilesenler hem ic carpima hem de normlara sifir katkida bulunur.
    Karsilastirma her zaman TEK bir indeks icinde, yani ayni modelin
    ayni boyuttaki vektorleri arasinda yapilir.

    Alternatifler degerlendirildi: boyutsuz `vector` kolonu HNSW indeksine
    izin vermez; boyut basina ayri tablo ise sorgu yolunu gereksiz
    karmasiklastirir. Bedeli depolamadir (384 boyutlu model icin ~4 kat).
    """
    if len(vector) > target:
        raise ValidationError(
            f"Gomme boyutu {len(vector)}, desteklenen en buyuk boyut {target}.",
            code="embedding_too_large",
        )
    if len(vector) == target:
        return vector
    return [*vector, *([0.0] * (target - len(vector)))]


# --- Arama -------------------------------------------------------------------


# TAM (exact) kosinus aramasi. Degerlendirme bir OLCUMDUR; yaklasik arama
# olcumu olculen seyden bagimsiz bir gurultuyle kirletir.
#
# Onceki surum `WHERE index_id = X ORDER BY embedding <=> q LIMIT k`
# diyordu. Tum indekslerin (tum projeler, tum modeller) vektorleri TEK
# tabloda ve TEK HNSW grafiginde duruyor; istatistik guncelse planlayici
# HNSW'yi seciyor, HNSW en fazla `hnsw.ef_search` (40) aday uretip
# `index_id` filtresini SONRADAN uyguluyordu (BUG-rag-10). Olculdu:
# top_k=100 isteginde sorgu basina 10-41 sonuc, bazi sorgularda 0 sonuc;
# ayni model iki kez olculunce recall@10 0.774 ile 0.850 arasinda oynadi
# ve iki modelin farki 2.3 kat abartildi. Sonuc autovacuum'un ne zaman
# calistigina bagliydi: tekrarlanamaz olcum.
#
# Duzeltme: once FILTRELE, sonra SIRALA. `MATERIALIZED` CTE planlayicinin
# sorguyu tek bir "ORDER BY <=> LIMIT" taramasina katlamasini (ve boylece
# HNSW'yi kullanmasini) yapisal olarak engeller; indeksin satirlari
# `index_id` btree'siyle (veya tam taramayla) okunur ve HER biri icin
# uzaklik hesaplanir. Esit uzaklikta sira `ordinal` ile belirlenir; ayni
# girdi her zaman ayni sirayi verir.
#
# Iki asama: once k'inci en kucuk uzaklik (`cutoff`) bulunur, parca
# tablosuyla YALNIZCA ona esit veya daha yakin satirlar birlestirilir
# (esitlikte sinirdaki tum satirlar dahil, yani `ordinal` sirasi yine
# tamdir). Tum satirlari birlestirip sonra kesmekle ayni sonucu verir;
# olculdu (20k parca, 384 boyut): 130 ms -> 80-90 ms.
#
# ANN yolu bilincli olarak YOK: degerlendirme disinda arama yapan bir uc
# (serving) yok ve olcum icin kesinlik zorunlu.
EXACT_VECTOR_SEARCH_SQL = """
WITH candidates AS MATERIALIZED (
    SELECT e.chunk_id, e.embedding <=> CAST(:query_vector AS vector) AS distance
    FROM rag_embeddings AS e
    WHERE e.index_id = :index_id
),
cutoff AS (
    SELECT distance FROM candidates ORDER BY distance OFFSET :top_k - 1 LIMIT 1
)
SELECT c.ordinal, candidates.distance
FROM candidates
JOIN rag_chunks AS c ON c.id = candidates.chunk_id
WHERE candidates.distance <= COALESCE((SELECT distance FROM cutoff), 'Infinity'::float8)
ORDER BY candidates.distance, c.ordinal
LIMIT :top_k
"""


def vector_search_params(
    *, index_id: uuid.UUID, query_vector: list[float], top_k: int
) -> dict[str, Any]:
    """`EXACT_VECTOR_SEARCH_SQL` parametreleri (testler EXPLAIN icin de kullanir)."""
    # Sorgu vektoru de kolon boyutuna doldurulur; aksi halde pgvector
    # boyut uyusmazligi hatasi verir. Metin bicimi pgvector'un giris
    # bicimidir; `CAST(... AS vector)` onu vektore cevirir.
    padded = pad_vector(query_vector)
    return {
        "query_vector": "[" + ",".join(repr(float(value)) for value in padded) + "]",
        "index_id": index_id,
        "top_k": int(top_k),
    }


async def search(
    session: AsyncSession,
    *,
    index_id: uuid.UUID,
    query_vector: list[float],
    top_k: int,
) -> list[tuple[int, float]]:
    """En yakin `top_k` parcayi (ordinal, benzerlik) olarak dondurur.

    TAM aramadir: her zaman min(top_k, indeksteki parca sayisi) satir
    doner ve sira, vektorler uzerinde hesaplanan kosinus siralamasinin
    aynisidir (bkz. `EXACT_VECTOR_SEARCH_SQL`).

    pgvector kosinus UZAKLIGI dondurur (`<=>`); benzerlik 1 - uzakliktir.
    Karsilastirmalarin okunabilir olmasi icin benzerlige cevrilir.
    """
    rows = (
        await session.execute(
            sql_text(EXACT_VECTOR_SEARCH_SQL),
            vector_search_params(index_id=index_id, query_vector=query_vector, top_k=top_k),
        )
    ).all()
    return [(int(ordinal), round(1.0 - float(value), 6)) for ordinal, value in rows]


# --- Anahtar kelime ve hibrit arama -----------------------------------------

# Reciprocal Rank Fusion sabiti. Iki siralamanin PUANLARI karsilastirilamaz
# (kosinus benzerligi vs ts_rank); RRF yalnizca SIRALARI kullandigi icin
# normalizasyon gerektirmez. 60 literaturdeki yaygin varsayilan.
RRF_K = 60


# Turkce harf katlama. Belge tarafi SQL'deki `rag_search_fold` (migration
# 0018), sorgu tarafi `search_fold`; ikisi AYNI tabloyu kullanir ve bir
# test esitliklerini korur. `translate` `lower`'dan ONCE uygulanir: `lower`
# veritabaninin ctype'ina baglidir (`en_US`'de "I" -> "i" ama noktasiz i
# (U+0131) oldugu gibi kalir; `tr_TR`'de "I" -> U+0131). Katlamadan sonra
# Turkce harf kalmaz.
_SEARCH_FOLD_SOURCE = (
    "I\u0130\u0131\u011e\u011f\u00dc\u00fc\u015e\u015f\u00d6\u00f6"
    "\u00c7\u00e7\u00c2\u00e2\u00ce\u00ee\u00db\u00fb"
)
_SEARCH_FOLD_TARGET = "iiigguussooccaaiiuu"
_SEARCH_FOLD_TABLE = {
    **str.maketrans(_SEARCH_FOLD_SOURCE, _SEARCH_FOLD_TARGET),
    # Birlesik ust nokta (NFD yazilmis noktali I = "I" + U+0307): silinir.
    0x0307: None,
}


def search_fold(value: str) -> str:
    """`rag_search_fold` SQL fonksiyonunun Python aynasi."""
    return value.translate(_SEARCH_FOLD_TABLE).lower()


# Soru kelimeleri ve islev kelimeleri (katlanmis yazimla). Sorgu terimleri
# VEYA ile birlestirildigi icin bunlar kalirsa neredeyse her parca eslesir
# ve siralamayi bozar. Kasitli olarak kisa tutuldu: icerik tasiyabilecek
# kelimeler ("zaman", "yok", "sonra") listede yok. "su" (icecek) katlamada
# "su" (isaret sifati, s-cedilla ile) ile ayni oldugu icin listede YOK.
KEYWORD_STOPWORDS = frozenset(
    {
        # Turkce soru kelimeleri ve soru ekleri
        "ne",
        "neler",
        "nedir",
        "nelerdir",
        "neydi",
        "neden",
        "nicin",
        "niye",
        "nasil",
        "nasildir",
        "hangi",
        "hangisi",
        "hangisidir",
        "hangileri",
        "kim",
        "kimdir",
        "kimler",
        "kimin",
        "kime",
        "kac",
        "kactir",
        "kacinci",
        "nerede",
        "nereye",
        "nereden",
        "neresi",
        "neresidir",
        "mi",
        "mu",
        "midir",
        "mudur",
        "miydi",
        "muydu",
        "acaba",
        # Turkce islev kelimeleri
        "bir",
        "birkac",
        "bu",
        "bunu",
        "bunun",
        "buna",
        "bunda",
        "bundan",
        "sunu",
        "sunun",
        "onu",
        "onun",
        "ona",
        "onda",
        "ondan",
        "ve",
        "veya",
        "ya",
        "yahut",
        "ile",
        "icin",
        "gibi",
        "kadar",
        "da",
        "de",
        "ki",
        "ama",
        "fakat",
        "ancak",
        "ise",
        "hem",
        "daha",
        "en",
        "cok",
        "her",
        "hic",
        "olan",
        "olarak",
        "diye",
        "yani",
        "hakkinda",
        "var",
        "vardir",
        # Ingilizce (karisik korpuslar icin)
        "the",
        "an",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "what",
        "which",
        "who",
        "how",
        "why",
        "when",
        "where",
        "does",
        "do",
        "did",
    }
)

# Turkce F5 kok bulma: her terimin ilk 5 harfi (Can ve ark. 2008, "Information
# retrieval on Turkish texts", JASIST). Eklemeli dilde tam kelime eslemesi
# "hasat"/"hasadi", "kurulur"/"kuruldu" gibi cekimleri kacirir; ilk 5 harf
# basit ve olculmus etkili bir taban cizgisidir. Belge tarafi kesilmez;
# sorgu terimi `onek:*` olarak eslenir, bu da "belgedeki kelime bu 5 harfle
# baslar" demektir.
KEYWORD_PREFIX_CHARS = 5
# Bundan kisa harf terimleri atilir (tek harfler).
KEYWORD_MIN_TERM_CHARS = 2
# Bu uzunluga kadar olan terimler onek degil TAM kelime olarak eslenir:
# "ab:*" "abd", "abdullah", "abone"... ile eslesir ve siralamayi bozar;
# "AB", "uc" (3), "ay" gibi iki harfli kelimeler ise tam eslemede anlamlidir.
# Olculdu (dolly-15k-tr, 132 soru): tam esleme recall@10 0.719 -> 0.726,
# MRR@10 0.757 -> 0.765; atmakla ayni sonuc ama kelimeyi kaybetmeden.
KEYWORD_EXACT_MAX_CHARS = 2

_APOSTROPHES = re.compile("['\u2019\u2018`\u00b4]")
_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class KeywordQuery:
    """Kullanici sorgusunun ayristirilmis hali (bkz. `parse_keyword_query`)."""

    # F5 onekleri: yalnizca [a-z0-9] karakterleri; `onek:*` olarak eslenir.
    prefixes: tuple[str, ...]
    # Tam eslenecek kelimeler (katlanmis): rakam icerenler (urun kodu, yil,
    # surum, hata no.) ve iki harfliler. Sunucuda ayristirilir.
    exact_words: tuple[str, ...]

    def is_empty(self) -> bool:
        return not self.prefixes and not self.exact_words


def parse_keyword_query(query: str) -> KeywordQuery:
    """Kullanici sorgusunu arama terimlerine ayirir.

    Onceki surum `plainto_tsquery` kullaniyordu: her kelime AND ile
    baglaniyordu ve Turkce dogal dil sorularinin (52/52) HICBIRI sonuc
    dondurmuyordu; hibrit arama saf vektore indirgeniyordu (BUG-rag-5).

    Adimlar:
      1. Kesme isaretinden sonraki ek atilir ("Igdir'in" -> "Igdir").
      2. Rakam iceren kelime (urun kodu "XK-4471", yil "1923", surum
         "v2.6") KESILMEZ ve onek olarak eslenmez: belge tarafindaki
         Postgres ayristiricisiyla AYNI sekilde belirteclere ayrilip AND
         ile baglanir (`'xk' & '-4471'`); "XK-4472" ile eslesmez. Python
         bu kurallari (isaretli sayi, ondalik, dosya adi...) kopyalamaya
         calismaz; ayristirma sunucuda yapilir.
      3. Diger kelimeler katlanir (`search_fold`) ve `[a-z0-9]+` ile
         belirteclere ayrilir; soru/islev kelimeleri ve tek harfler atilir.
      4. Kalan her terim F5 onegi olur: "baslar" -> basla:*. Iki harfli
         terimler tam kelime olarak eslenir (bkz. KEYWORD_EXACT_MAX_CHARS).

    Terimler VEYA (|) ile birlestirilir ve `ts_rank_cd` ile siralanir.
    Ifade YALNIZCA bu terimlerden ve sabit operatorlerden kurulur;
    kullanici tsquery sozdizimi yazamaz.
    """
    prefixes: list[str] = []
    exact_words: list[str] = []
    for raw_word in query.split():
        base = _APOSTROPHES.split(raw_word, maxsplit=1)[0]
        folded = search_fold(base)
        if any(ch.isdigit() for ch in folded):
            exact_words.append(folded)
            continue
        for token in _TOKEN.findall(folded):
            if len(token) < KEYWORD_MIN_TERM_CHARS or token in KEYWORD_STOPWORDS:
                continue
            if len(token) <= KEYWORD_EXACT_MAX_CHARS:
                exact_words.append(token)
                continue
            prefixes.append(token[:KEYWORD_PREFIX_CHARS])
    return KeywordQuery(
        prefixes=tuple(dict.fromkeys(prefixes)), exact_words=tuple(dict.fromkeys(exact_words))
    )


# Terimlerden tsquery kurar. Onekler `quote_literal` ile tirnaklanir; rakamli
# kelimeler belge tarafiyla AYNI ayristiriciya (`plainto_tsquery('simple')`)
# verilir. Sonuc tsquery'nin kanonik metin bicimidir; bos sorgu NULL doner.
KEYWORD_QUERY_SQL = """
SELECT string_agg(part, ' | ')
FROM (
    SELECT quote_literal(term) || ':*' AS part
    FROM unnest(CAST(:prefixes AS text[])) AS term
    UNION ALL
    SELECT '(' || CAST(plainto_tsquery('simple'::regconfig, word) AS text) || ')'
    FROM unnest(CAST(:exact_words AS text[])) AS word
    WHERE numnode(plainto_tsquery('simple'::regconfig, word)) > 0
) AS parts
"""

# Belge ifadesi migration 0018'deki GIN indeksinin ifadesiyle BIREBIR ayni
# olmali; aksi halde indeks kullanilmaz. Esit puanda sira `ordinal` ile
# belirlenir: aksi halde LIMIT siniri belirsizdi ve ayni degerlendirme iki
# kez calisinca farkli sonuc verebiliyordu.
KEYWORD_DOCUMENT_SQL = "to_tsvector('simple'::regconfig, rag_search_fold(c.text))"
KEYWORD_SEARCH_SQL = """
SELECT c.ordinal,
       ts_rank_cd(
           to_tsvector('simple'::regconfig, rag_search_fold(c.text)),
           CAST(:tsquery AS tsquery)
       ) AS rank
FROM rag_chunks AS c
WHERE c.corpus_id = :corpus_id
  AND to_tsvector('simple'::regconfig, rag_search_fold(c.text)) @@ CAST(:tsquery AS tsquery)
ORDER BY rank DESC, c.ordinal
LIMIT :top_k
"""


async def compile_keyword_query(session: AsyncSession, query: str) -> str | None:
    """Kullanici sorgusunun tsquery karsiligi (kanonik metin); terim yoksa None."""
    parsed = parse_keyword_query(query)
    if parsed.is_empty():
        return None
    compiled = (
        await session.execute(
            sql_text(KEYWORD_QUERY_SQL),
            {"prefixes": list(parsed.prefixes), "exact_words": list(parsed.exact_words)},
        )
    ).scalar_one_or_none()
    return str(compiled) if compiled else None


async def keyword_search(
    session: AsyncSession, *, corpus_id: uuid.UUID, query: str, top_k: int
) -> list[tuple[int, float]]:
    """Tam metin aramasi; (ordinal, puan) doner.

    Turkce harf katlamali (`rag_search_fold`), soru kelimeleri atilmis,
    F5 onekli VEYA sorgusu (bkz. `parse_keyword_query`). Kod ve numaralar
    birebir eslenir.
    """
    tsquery = await compile_keyword_query(session, query)
    if tsquery is None:
        return []
    rows = (
        await session.execute(
            sql_text(KEYWORD_SEARCH_SQL),
            {"tsquery": tsquery, "corpus_id": corpus_id, "top_k": int(top_k)},
        )
    ).all()
    return [(int(ordinal), round(float(value), 6)) for ordinal, value in rows]


def reciprocal_rank_fusion(
    rankings: list[list[int]], *, top_k: int, k: int = RRF_K
) -> list[tuple[int, float]]:
    """Birden cok siralamayi tek siralamada birlestirir.

    Her siralamada bir ogenin katkisi `1 / (k + sira)`. Puanlar degil
    SIRALAR kullanildigi icin olcekleri farkli sistemler (kosinus vs
    ts_rank) karsilastirilabilir hale gelir.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, ordinal in enumerate(ranking, start=1):
            scores[ordinal] = scores.get(ordinal, 0.0) + 1.0 / (k + position)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [(ordinal, round(score, 6)) for ordinal, score in ordered[:top_k]]


async def hybrid_search(
    session: AsyncSession,
    *,
    index_id: uuid.UUID,
    corpus_id: uuid.UUID,
    query_vector: list[float],
    query_text: str,
    top_k: int,
) -> list[tuple[int, float]]:
    """Anlamsal + anahtar kelime aramasinin RRF ile birlesimi.

    Tek basina anlamsal arama, kelimenin kendisinin onemli oldugu
    sorgularda kaybeder; tek basina anahtar kelime ise es anlamlilari
    kaciririr. Ikisi birlikte calisir.

    Her iki taraftan da `top_k`'nin iki kati cekilir: fuzyonda alt
    siralardan yukari cikan ogeler olur, dar bir pencere onlari keserdi.
    """
    window = top_k * 2
    semantic = await search(session, index_id=index_id, query_vector=query_vector, top_k=window)
    lexical = await keyword_search(session, corpus_id=corpus_id, query=query_text, top_k=window)
    return reciprocal_rank_fusion(
        [[ordinal for ordinal, _ in semantic], [ordinal for ordinal, _ in lexical]],
        top_k=top_k,
    )


# --- Sorgu kumesi ------------------------------------------------------------


def validate_queries(queries: list[dict[str, Any]], *, chunk_count: int) -> list[dict[str, Any]]:
    """Sorgu kumesini dogrular.

    En sik hata, var olmayan bir parca sirasina atifta bulunmaktir; bu,
    sessizce sifir recall uretir ve modelin kotu oldugu sanilir.
    """
    if not queries:
        raise ValidationError("Sorgu kumesi bos olamaz.", code="empty_query_set")

    cleaned: list[dict[str, Any]] = []
    for position, entry in enumerate(queries, start=1):
        text = str(entry.get("query", "")).strip()
        if not text:
            raise ValidationError(f"{position}. sorgu bos.", code="empty_query")

        raw = entry.get("relevant_chunk_ordinals") or []
        if not isinstance(raw, list):
            raise ValidationError(
                f"{position}. sorguda 'relevant_chunk_ordinals' dizi olmalidir.",
                code="invalid_relevant",
            )
        ordinals = sorted({int(value) for value in raw})
        out_of_range = [o for o in ordinals if o < 0 or o >= chunk_count]
        if out_of_range:
            raise ValidationError(
                f"{position}. sorgu var olmayan parcalara atifta bulunuyor: {out_of_range}. "
                f"Korpusta {chunk_count} parca var.",
                code="ordinal_out_of_range",
            )
        reference = str(entry.get("reference_answer") or "").strip()
        cleaned.append(
            {
                "query": text,
                "relevant_chunk_ordinals": ordinals,
                "note": (str(entry["note"]).strip() if entry.get("note") else None),
                # Uctan uca olcumde yanit buna karsi puanlanir; bos: puanlanmaz.
                "reference_answer": reference or None,
            }
        )
    return cleaned


async def create_query_set(
    session: AsyncSession,
    *,
    corpus_id: uuid.UUID,
    name: str,
    description: str | None,
    queries: list[dict[str, Any]],
    user_id: uuid.UUID | None,
) -> RagQuerySet:
    corpus = await get_corpus(session, corpus_id)
    cleaned = validate_queries(queries, chunk_count=corpus.chunk_count)

    duplicate = (
        await session.execute(
            select(RagQuerySet).where(RagQuerySet.corpus_id == corpus_id, RagQuerySet.name == name)
        )
    ).scalar_one_or_none()
    if duplicate is not None:
        raise ConflictError("Bu adda bir sorgu kumesi zaten var.", code="query_set_exists")

    query_set = RagQuerySet(
        corpus_id=corpus_id,
        name=name,
        description=description,
        query_count=len(cleaned),
        queries_json=cleaned,
        created_by_id=user_id,
    )
    session.add(query_set)
    await session.flush()
    return query_set


# --- Degerlendirme -----------------------------------------------------------


async def create_evaluation(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    index_id: uuid.UUID,
    query_set_id: uuid.UUID,
    top_k: int,
    retrieval_mode: str,
    rerank_top_n: int | None,
    reranker_model_version_id: uuid.UUID | None,
    reranker_model_ref: str | None,
    user_id: uuid.UUID | None,
    inference_session_id: uuid.UUID | None = None,
    generation: dict[str, Any] | None = None,
) -> RagEvaluation:
    index = (
        await session.execute(select(RagIndex).where(RagIndex.id == index_id))
    ).scalar_one_or_none()
    if index is None:
        raise NotFoundError("Indeks bulunamadi.")
    if index.status != "ready":
        raise ConflictError(
            f"Indeks hazir degil (durum: {index.status}). Once indekslemeyi tamamlayin.",
            code="index_not_ready",
        )

    query_set = (
        await session.execute(select(RagQuerySet).where(RagQuerySet.id == query_set_id))
    ).scalar_one_or_none()
    if query_set is None:
        raise NotFoundError("Sorgu kumesi bulunamadi.")
    if query_set.corpus_id != index.corpus_id:
        raise ValidationError(
            "Sorgu kumesi ve indeks ayni korpusa ait olmalidir; aksi halde "
            "parca siralari farkli seyleri gosterir.",
            code="corpus_mismatch",
        )
    if rerank_top_n is not None and rerank_top_n < top_k:
        raise ValidationError(
            "Yeniden siralanacak aday sayisi, olculen k degerinden kucuk olamaz.",
            code="invalid_rerank_top_n",
        )

    if inference_session_id is not None:
        from app.models.inference import InferenceSession
        from app.services import inference

        record = await session.get(InferenceSession, inference_session_id)
        if record is None:
            raise NotFoundError("Cikarim oturumu bulunamadi.", code="inference_session_not_found")
        if record.project_id != project_id:
            raise ValidationError(
                "Yanit uretecek oturum bu projede olmali.", code="target_project_mismatch"
            )
        inference.require_ready(record)
        inference.require_engine(record, pooling=False)
        if generation and int(generation.get("context_top_n") or 0) > top_k:
            raise ValidationError(
                "Baglama giren parca sayisi, getirilen parca sayisindan (top_k) fazla olamaz.",
                code="invalid_context_top_n",
            )

    evaluation = RagEvaluation(
        project_id=project_id,
        index_id=index_id,
        query_set_id=query_set_id,
        reranker_model_version_id=reranker_model_version_id,
        reranker_model_ref=reranker_model_ref,
        top_k=top_k,
        retrieval_mode=retrieval_mode,
        rerank_top_n=rerank_top_n,
        inference_session_id=inference_session_id,
        generation_json=dict(generation or {}) if inference_session_id else {},
        status="queued",
        created_by_id=user_id,
    )
    session.add(evaluation)
    await session.flush()
    return evaluation


# --- Iptal ve calisma seridi ---------------------------------------------------

# Bitmis kayit: iptal edilemez.
INDEX_TERMINAL = frozenset({"ready", "failed", "cancelled"})
EVALUATION_TERMINAL = frozenset({"completed", "failed", "cancelled"})


def request_index_cancel(index: RagIndex) -> bool:
    """Indeksleme iptal istegi; calisiyor muydu doner.

    Kuyruktaki kayit hemen `cancelled` olur. Calisani yurutucu kapatir:
    istegi gorur, konteyneri durdurur; yarim vektorler yazilmaz, indeksin
    onceki vektorleri silinmez (`workers/rag_runner.py`).
    """
    if index.status in INDEX_TERMINAL:
        raise ConflictError("Indeksleme zaten sonlanmis.", code="rag_terminal")
    index.cancel_requested_at = utcnow()
    if index.status == "running":
        return True
    mark_index_cancelled(index)
    return False


def mark_index_cancelled(index: RagIndex) -> None:
    index.status = "cancelled"
    index.error_message = "Indeksleme kullanici tarafindan iptal edildi."
    index.finished_at = utcnow()


def request_evaluation_cancel(evaluation: RagEvaluation) -> bool:
    """RAG degerlendirmesi iptal istegi; calisiyor muydu doner."""
    if evaluation.status in EVALUATION_TERMINAL:
        raise ConflictError("Degerlendirme zaten sonlanmis.", code="rag_terminal")
    evaluation.cancel_requested_at = utcnow()
    if evaluation.status == "running":
        return True
    mark_evaluation_cancelled(evaluation)
    return False


def mark_evaluation_cancelled(evaluation: RagEvaluation) -> None:
    evaluation.status = "cancelled"
    evaluation.error_message = "Retrieval degerlendirmesi kullanici tarafindan iptal edildi."
    evaluation.finished_at = utcnow()


async def gpu_lane_busy(session: AsyncSession) -> bool:
    """GPU'yu tutan ya da bekleyen is var mi.

    Egitim, model degerlendirmesi, GPU disa aktarimi ya da acik bir cikarim
    oturumu (bellek payini tutar) varsa GPU seridi doludur.
    """
    from app.models.enums import ExportStatus, JobStatus
    from app.models.evaluation import EvaluationRun
    from app.models.inference import InferenceSession
    from app.models.outputs import ExportJob
    from app.models.training import TrainingJob
    from app.services import inference
    from app.services.exports import GPU_TARGETS

    checks = (
        select(TrainingJob.id).where(
            TrainingJob.status.in_(
                [str(JobStatus.QUEUED), str(JobStatus.PREPARING), str(JobStatus.RUNNING)]
            )
        ),
        select(EvaluationRun.id).where(EvaluationRun.status.in_(["queued", "running"])),
        select(ExportJob.id).where(
            ExportJob.status.in_(
                [str(ExportStatus.QUEUED), str(ExportStatus.PREPARING), str(ExportStatus.RUNNING)]
            ),
            ExportJob.target.in_([str(target) for target in GPU_TARGETS]),
        ),
        select(InferenceSession.id).where(InferenceSession.status.in_(sorted(inference.ACTIVE))),
    )
    for query in checks:
        if (await session.execute(query.limit(1))).first() is not None:
            return True
    return False


async def rag_queue(session: AsyncSession) -> tuple[str, str]:
    """RAG isinin kuyrugu ve secimin nedeni.

    Nedenler: `single_lane` (birlesik bellek: her konteyner isi GPU
    kuyrugunda), `configured_cpu`, `no_cuda`, `configured_gpu`, `gpu_idle`,
    `gpu_busy`. GPU kuyrugundaki RAG konteyneri GPU alir
    (`workers/rag_runner.py`).
    """
    from app.core.config import settings
    from app.services.nodes import current_node
    from app.services.queue import QUEUE_CPU, QUEUE_GPU

    if settings.unified_memory_single_lane:
        return QUEUE_GPU, "single_lane"
    if settings.rag_device == "cpu":
        return QUEUE_CPU, "configured_cpu"
    node = await current_node(session)
    if node is None or str(node.backend or "") != "cuda":
        return QUEUE_CPU, "no_cuda"
    if settings.rag_device == "gpu":
        return QUEUE_GPU, "configured_gpu"
    if await gpu_lane_busy(session):
        return QUEUE_CPU, "gpu_busy"
    return QUEUE_GPU, "gpu_idle"
