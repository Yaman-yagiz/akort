"""Retrieval degerlendirmesi semasi (ADR-0012)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from app.schemas.failure import FailureOut, failure_out
from app.services.failure_text import RAG_EVALUATION, RAG_INDEX


class CorpusCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: uuid.UUID
    name: str = Field(min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=2000)
    dataset_version_id: uuid.UUID
    text_field: str = Field(default="text", max_length=80)
    chunk_size: int = Field(default=512, ge=64, le=4000)
    chunk_overlap: int = Field(default=64, ge=0, le=1000)
    # Her parcaya eklenecek ust baglam. Bos birakilirsa davranis degismez.
    context_fields: list[str] = Field(default_factory=list, max_length=5)
    # Ayri bir baslik alani olmayan veri setleri icin: belgenin ilk satiri.
    context_from_heading: bool = False


class CorpusOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str | None
    source_dataset_version_id: uuid.UUID | None
    text_field: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    context_fields: list[str] = Field(default_factory=list)
    context_from_heading: bool = False
    created_at: datetime


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    ordinal: int
    # Gommeye giden metin: baglam + govde.
    text: str
    # Eklenen ust baglam; yoksa None.
    context: str | None = None
    source_row: int | None
    token_estimate: int | None


class ChunkPreviewRequest(BaseModel):
    """Korpus OLUSTURMADAN parcalama ayarlarini denemek icin."""

    model_config = ConfigDict(extra="forbid")

    project_id: uuid.UUID
    dataset_version_id: uuid.UUID
    text_field: str = Field(default="text", max_length=80)
    chunk_size: int = Field(default=512, ge=64, le=4000)
    chunk_overlap: int = Field(default=0, ge=0, le=1000)
    # Her parcaya eklenecek ust baglam. Bos birakilirsa davranis degismez.
    context_fields: list[str] = Field(default_factory=list, max_length=5)
    # Ayri bir baslik alani olmayan veri setleri icin: belgenin ilk satiri.
    context_from_heading: bool = False
    sample_rows: int = Field(default=200, ge=1, le=2000)
    preview_chunks: int = Field(default=8, ge=1, le=50)


class PreviewWarning(BaseModel):
    """Onizleme uyarisi: makine kodu + okunabilir aciklama."""

    code: str
    message: str


class ChunkPreviewOut(BaseModel):
    """Ayarlarin sonucu. Ornekleme yapildiysa bu ACIKCA bildirilir."""

    total_rows: int
    sampled_rows: int
    # Ornekten uretilen GERCEK parca sayisi.
    chunks_from_sample: int
    # Tum veri setine dogrusal genisletme. sampled == total ise kesindir.
    estimated_total_chunks: int
    is_estimate: bool
    # `text_field` bulunamayan veya metin olmayan satirlar: yanlis alan adi
    # secildiginde korpus sessizce bos kalirdi.
    rows_missing_text_field: int
    # Ayni belgenin ardisik parcalarinin kacinda cakisma gercekten
    # uygulandi (0-1). Belgeler arasi sinirlar ve baglam oneki sayilmaz.
    overlap_effective_ratio: float = 0.0
    # Uygulanan en kucuk cakisma butcesi. Baglam oneki parca butcesini
    # daraltinca istenen cakismadan kucuk olabilir.
    effective_overlap_min: int = 0
    # Baglam onekinin parca metnindeki payi. Yuksekse gommeler yakinsar.
    context_ratio: float = 0.0
    available_fields: list[str] = Field(default_factory=list)
    chunk_chars_min: int = 0
    chunk_chars_mean: float = 0.0
    chunk_chars_max: int = 0
    estimated_tokens_per_chunk: int = 0
    chunks: list[ChunkOut] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # `warnings` ile ayni sirada; her kodun okunabilir aciklamasi.
    warning_details: list[PreviewWarning] = Field(default_factory=list)


class IndexCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=120)
    base_model_id: uuid.UUID | None = None
    model_version_id: uuid.UUID | None = None
    model_ref: str | None = Field(
        default=None,
        max_length=300,
        description=(
            "Hugging Face depo kimligi ('kurulus/model'). Dosya yolu veya URL kabul "
            "edilmez. base_model_id veya model_version_id verilmisse oradan turetilir."
        ),
    )
    normalized: bool = True


class IndexOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    corpus_id: uuid.UUID
    label: str
    model_ref: str
    dimensions: int
    normalized: bool
    status: str
    embedded_count: int
    error_message: str | None
    # Gomme konteynerinin ciktisi. RAG isleri olay bildirmez; konteynerin
    # soyledikleri baska hicbir yerde durmuyor.
    container_log: str | None = None
    # Vektorlerin nasil uretildigi: onek politikasi, kesme olcumu. Bos =
    # olculmedi (bu ozellikten once kurulmus veya henuz kurulmamis indeks).
    embedding_info: dict[str, Any] = Field(default_factory=dict)
    # Uygulanan onek politikasi: "e5" ("passage: "/"query: ") veya "none".
    prefix_policy: str | None = None
    # Modelin azami dizi uzunlugu (token) ve onu asip KESILEN parca sayisi.
    # Kesilen parcanin sonu gommeye hic girmez; None = olculmedi.
    max_seq_length: int | None = None
    truncated_chunk_count: int | None = None
    truncated_ratio: float | None = None
    cancel_requested_at: datetime | None = None
    # Gommenin calistigi cihaz (`cuda` / `cpu`); None = bilinmiyor.
    device: str | None = None
    started_at: datetime | None
    finished_at: datetime | None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        """Hata ozetinin kodu ve AYRI ham ciktisi (`error_message` degismez)."""
        return failure_out(RAG_INDEX, self.error_message)


class QueryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    relevant_chunk_ordinals: list[int] = Field(default_factory=list, max_length=200)
    note: str | None = Field(default=None, max_length=500)
    # Uctan uca olcum: oturumun urettigi yanit buna karsi puanlanir
    # (ROUGE-L, tam eslesme). Bos: yanit saklanir ama puanlanmaz.
    reference_answer: str | None = Field(default=None, max_length=8000)


class QuerySetCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=2000)
    queries: list[QueryEntry] = Field(min_length=1, max_length=2000)


class RagSearchRequest(BaseModel):
    """Belgelerle sohbet: indekste canli arama (ADR-0016)."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    # Yeniden siralamasiz en iyi olculen yol vektor (hukuk korpusu: hit@5 0,914,
    # hibrit 0,898); hibrit ancak yeniden siralamayla one gecti (0,968).
    retrieval_mode: Literal["vector", "keyword", "hybrid"] = "vector"
    # Bos: indeksin modelini sunan hazir gomme oturumu kendiliginden secilir.
    embedding_session_id: uuid.UUID | None = None
    rerank: bool = False
    rerank_session_id: uuid.UUID | None = None
    rerank_top_n: int = Field(default=30, ge=5, le=100)


class RagSearchHit(BaseModel):
    ordinal: int
    score: float
    text: str
    context: str | None = None
    source_row: int | None = None


class RagSearchPrompt(BaseModel):
    """Uctan uca degerlendirmedeki istem: varsayilan sistem istemi ve baglamli soru."""

    system: str
    user: str


class RagSearchOut(BaseModel):
    hits: list[RagSearchHit]
    prompt: RagSearchPrompt
    retrieval_mode: str
    reranked: bool
    embedding_session_id: uuid.UUID | None = None
    rerank_session_id: uuid.UUID | None = None
    index_id: uuid.UUID
    corpus_id: uuid.UUID
    latency_ms: float


class QuerySetFromDataset(BaseModel):
    """Ilgi etiketleri, sorunun KAYNAK METIN kolonundan kurulur (services/rag_query_sets.py)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=2000)
    dataset_version_id: uuid.UUID
    # Bos: butun bolumler. Ince ayarli bir modeli olcerken `test` secilmeli:
    # egitimde gorulen sorular cevabi ezberden verir, olcum sisirilir.
    split: Literal["train", "validation", "test"] | None = "test"
    query_field: str = Field(min_length=1, max_length=80)
    # Korpusun kaynak satiriyla AYNI metni tasiyan kolon (or. `context`).
    source_field: str = Field(min_length=1, max_length=80)
    reference_field: str | None = Field(default=None, max_length=80)
    limit: int = Field(default=2000, ge=1, le=2000)
    seed: int = 42


class QuerySetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    corpus_id: uuid.UUID
    name: str
    description: str | None
    query_count: int
    created_at: datetime


class QuerySetBuildOut(BaseModel):
    query_set: QuerySetOut
    # rows, matched, unmatched, empty, oversized, used, documents, unmatched_examples
    stats: dict[str, Any]


class EvaluationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index_id: uuid.UUID
    query_set_id: uuid.UUID
    top_k: int = Field(default=10, ge=1, le=100)
    rerank_top_n: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description=(
            "Yeniden siralamaya girecek aday sayisi. Reranker'in KATKISI boylece ayri olculur."
        ),
    )
    reranker_model_version_id: uuid.UUID | None = None
    reranker_model_ref: str | None = Field(
        default=None,
        max_length=300,
        description=(
            "Hugging Face depo kimligi ('kurulus/model'). Dosya yolu veya URL kabul edilmez."
        ),
    )
    # Ayni indeks uzerinde farkli stratejiler olculebilsin diye acik
    # secim: yalnizca anlamsal, yalnizca anahtar kelime, veya ikisi.
    retrieval_mode: Literal["vector", "keyword", "hybrid"] = "vector"
    # Uctan uca: getirilen ilk N parcayla bu cikarim oturumu yanit uretir.
    inference_session_id: uuid.UUID | None = None
    generation: GenerationConfig | None = None


class GenerationConfig(BaseModel):
    """Uctan uca olcumde yanit uretimi."""

    model_config = ConfigDict(extra="forbid")

    # 0: kapali kitap taban cizgisi - soru baglamsiz sorulur, ayni sorgular ve
    # ayni puanlamayla "RAG ne kazandiriyor" olculur.
    context_top_n: int = Field(default=5, ge=0, le=50)
    max_tokens: int = Field(default=256, ge=1, le=8192)
    system_prompt: str | None = Field(default=None, max_length=4000)


class EvaluationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    index_id: uuid.UUID
    query_set_id: uuid.UUID
    top_k: int
    retrieval_mode: str = "vector"
    rerank_top_n: int | None
    reranker_model_ref: str | None
    inference_session_id: uuid.UUID | None = None
    generation_json: dict[str, Any] = Field(default_factory=dict)
    status: str
    results_json: dict[str, Any]
    error_message: str | None
    cancel_requested_at: datetime | None = None
    device: str | None = None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        """Hata ozetinin kodu ve AYRI ham ciktisi (`error_message` degismez)."""
        return failure_out(RAG_EVALUATION, self.error_message)


class EvaluationDetail(EvaluationOut):
    per_query_json: list[Any] = Field(default_factory=list)
    # Gomme ve (varsa) yeniden siralama konteynerlerinin ciktisi.
    container_log: str | None = None
    # Kirilim, getirilen parcalarin METNINI gostermek icin korpusu bilmek
    # zorunda. Arayuzdeki "aktif korpus" secimi bu degerlendirmeninkinden
    # farkli olabilir; o zaman yanlis korpustan parca istenirdi.
    corpus_id: uuid.UUID | None = None


class ComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_evaluation_id: uuid.UUID
    candidate_evaluation_id: uuid.UUID


class GroundingRequest(BaseModel):
    """Cevap getirilen parcalara dayaniyor mu (services/rag_grounding.py)."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(max_length=20_000)
    contexts: list[str] = Field(min_length=1, max_length=20)

    @field_validator("contexts")
    @classmethod
    def _bounded(cls, value: list[str]) -> list[str]:
        if any(len(text) > 16_000 for text in value):
            raise ValueError("Her parca en fazla 16.000 karakter olabilir.")
        return value


class GroundingOut(BaseModel):
    support: float | None
    content_words: int
    unsupported_numbers: list[str]
