"""Retrieval degerlendirmesi veri modeli (ADR-0012).

Platform iki retrieval bileseni de egitiyor (bi-encoder ve cross-encoder)
ama egitilen modelin GERCEKTEN daha iyi getirip getirmedigini olcemiyordu.
Bu modul o bosluğu kapatir.

Kapsam disi: sohbet, uretim (generation), canli sorgu servisi. Sozlesme
§18 serving'i disarida birakir; burasi bir DEGERLENDIRME yoludur.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

# Desteklenen en buyuk gomme boyutu. pgvector kolonu sabit boyut ister;
# daha kucuk modellerin vektorleri bu boyuta SIFIRLA DOLDURULUR (kosinus
# birebir korunur, bkz. `services.rag.pad_vector`) ve `dimensions` alani
# gercek boyutu tasir. Karsilastirma her zaman TEK bir indeksin, yani ayni
# modelin vektorleri arasinda yapilir.
MAX_EMBEDDING_DIM = 1536


class RagCorpus(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Uzerinde retrieval olculecek belge kumesi."""

    __tablename__ = "rag_corpora"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_rag_corpora_project_id"),)

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    # Korpus bir veri seti versiyonundan turer: koken izlenebilir kalir.
    source_dataset_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="SET NULL")
    )
    text_field: Mapped[str] = mapped_column(String(80), nullable=False, default="text")
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False, default=512)
    chunk_overlap: Mapped[int] = mapped_column(Integer, nullable=False, default=64)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Her parcaya eklenecek ust baglam. Bos ve False ise davranis degismez.
    context_fields: Mapped[list[Any]] = mapped_column(default=list)
    context_from_heading: Mapped[bool] = mapped_column(nullable=False, default=False)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    chunks: Mapped[list[RagChunk]] = relationship(
        back_populates="corpus", cascade="all, delete-orphan"
    )


class RagChunk(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Korpusun tek bir parcasi. Metin burada, vektor `RagEmbedding`'de."""

    __tablename__ = "rag_chunks"
    __table_args__ = (
        UniqueConstraint("corpus_id", "ordinal", name="uq_rag_chunks_corpus_id"),
        Index("ix_rag_chunks_corpus_id_ordinal", "corpus_id", "ordinal"),
    )

    corpus_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_corpora.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    # Hangi kaynak satirdan geldigi: bir sonucu belgeye kadar izlemek icin.
    source_row: Mapped[int | None] = mapped_column(Integer)
    token_estimate: Mapped[int | None] = mapped_column(Integer)
    # `text` = baglam + govde (gommeye giden). `context` ayrica tutulur ki
    # arayuz eklenen kismi isaretleyebilsin.
    context: Mapped[str | None] = mapped_column(Text)
    meta_json: Mapped[dict[str, Any]] = mapped_column(default=dict)

    corpus: Mapped[RagCorpus] = relationship(back_populates="chunks")


class RagIndex(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Bir korpusun BELIRLI bir modelle uretilmis gomme kumesi.

    Ayni korpus birden fazla modelle indekslenebilir; karsilastirmanin
    tum anlami budur.
    """

    __tablename__ = "rag_indexes"
    __table_args__ = (UniqueConstraint("corpus_id", "label", name="uq_rag_indexes_corpus_id"),)

    corpus_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_corpora.id", ondelete="CASCADE"), index=True
    )
    # Kullanicinin verdigi ad: "taban model", "v3 ince ayarli" gibi.
    label: Mapped[str] = mapped_column(String(120), nullable=False)
    # Ya katalogdaki bir taban model ya da platformda uretilmis bir versiyon.
    base_model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("base_models.id", ondelete="SET NULL")
    )
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id", ondelete="SET NULL")
    )
    model_ref: Mapped[str] = mapped_column(String(300), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    normalized: Mapped[bool] = mapped_column(nullable=False, default=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    embedded_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text)
    # Konteynerin ham ciktisinin son satirlari. RAG isleri olay bildirmez
    # (bkz. RunSpec.reports_events); konteynerin soyledikleri yalnizca
    # burada kalir - basarili kosuda da, basarisizda da.
    container_log: Mapped[str | None] = mapped_column(Text)
    # Vektorlerin NASIL uretildigi (migration 0018): uygulanan onek
    # politikasi (e5 "passage: "/"query: ") ve modelin azami dizi
    # uzunlugunu asip KESILEN parca sayisi. Bos sozluk = olculmedi (bu
    # surumden once kurulmus indeks).
    embedding_info: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Calisan indekslemenin iptal istegi (migration 0033).
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Konteynerin bildirdigi cihaz: `cuda` / `cpu`. Bos = bilinmiyor (eski kayit).
    device: Mapped[str | None] = mapped_column(String(8))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    # API yanitinda ust duzeyde gorunen olcumler (`IndexOut`). Degerler
    # `embedding_info`'dan okunur; olculmemisse None doner.
    @property
    def prefix_policy(self) -> str | None:
        value = (self.embedding_info or {}).get("prefix_policy")
        return str(value) if value is not None else None

    @property
    def max_seq_length(self) -> int | None:
        value = (self.embedding_info or {}).get("max_seq_length")
        return int(value) if value is not None else None

    @property
    def truncated_chunk_count(self) -> int | None:
        value = (self.embedding_info or {}).get("truncated_chunk_count")
        return int(value) if value is not None else None

    @property
    def truncated_ratio(self) -> float | None:
        value = (self.embedding_info or {}).get("truncated_ratio")
        return float(value) if value is not None else None


class RagEmbedding(UUIDPrimaryKeyMixin, Base):
    """Tek bir parcanin tek bir indeksteki vektoru."""

    __tablename__ = "rag_embeddings"
    __table_args__ = (UniqueConstraint("index_id", "chunk_id", name="uq_rag_embeddings_index_id"),)

    index_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_indexes.id", ondelete="CASCADE"), index=True
    )
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_chunks.id", ondelete="CASCADE"), index=True
    )
    embedding: Mapped[Any] = mapped_column(Vector(MAX_EMBEDDING_DIM), nullable=False)


class RagQuerySet(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Sorgu ve beklenen sonuc kumesi (gold set)."""

    __tablename__ = "rag_query_sets"
    __table_args__ = (UniqueConstraint("corpus_id", "name", name="uq_rag_query_sets_corpus_id"),)

    corpus_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_corpora.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    query_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # [{"query": str, "relevant_chunk_ordinals": [int], "note": str|null}]
    queries_json: Mapped[list[Any]] = mapped_column(default=list)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )


class RagEvaluation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Bir indeks + bir sorgu kumesi uzerinde olculen retrieval kalitesi."""

    __tablename__ = "rag_evaluations"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    index_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_indexes.id", ondelete="CASCADE"), index=True
    )
    query_set_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_query_sets.id", ondelete="CASCADE"), index=True
    )
    # Yeniden siralama uygulandiysa hangi modelle: reranker'in KATKISI ayri
    # olculur, cunku maliyeti gercekten karsiliginda mi sorusu sayiyla
    # yanitlanmali.
    reranker_model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id", ondelete="SET NULL")
    )
    reranker_model_ref: Mapped[str | None] = mapped_column(String(300))
    top_k: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    # vector | keyword | hybrid. Hangi arama stratejisiyle olculdugu
    # kaydedilmezse iki degerlendirme karsilastirilamaz.
    retrieval_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="vector")
    rerank_top_n: Mapped[int | None] = mapped_column(Integer)
    # Uctan uca olcum: getirilen parcalarla bir cikarim oturumu YANIT uretir.
    # Bos: yalnizca getirme (retrieval) olculur.
    inference_session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("inference_sessions.id", ondelete="SET NULL")
    )
    generation_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    results_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    per_query_json: Mapped[list[Any]] = mapped_column(default=list)
    error_message: Mapped[str | None] = mapped_column(Text)
    # Konteynerin ham ciktisinin son satirlari. RAG isleri olay bildirmez
    # (bkz. RunSpec.reports_events); konteynerin soyledikleri yalnizca
    # burada kalir - basarili kosuda da, basarisizda da.
    container_log: Mapped[str | None] = mapped_column(Text)
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    device: Mapped[str | None] = mapped_column(String(8))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
