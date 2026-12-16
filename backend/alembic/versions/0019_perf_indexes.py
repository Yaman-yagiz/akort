"""Yoklanan ve artimli okunan sorgular icin eksik indeksler.

Her indeks bir sorgu planiyla gerekcelendirildi (1M telemetri, 500k log
satiri; EXPLAIN ANALYZE, sicak onbellek):

- ``gpu_telemetry`` uzerinde ``ts`` icin BRIN: `/infrastructure/telemetry`
  penceresi (dugum/kosu filtresiz) yalnizca `ts` ile suzuyordu; `(node_id,
  ts)` indeksi kullanilamiyordu. Plan: paralel tam tarama + top-N siralama,
  50-68 ms (60 dk), 24 saatlik pencerede ~90 ms; tablo ile dogrusal buyur.
  BRIN ile: 0,7 ms (60 dk) / 18 ms (24 sa, 5000 ornek).
  Neden B-tree degil: `ts` uzerinde B-tree denendi; planlayici "dugumun EN
  SON ornegi" (`node_id = X ORDER BY ts DESC LIMIT 1`, LATERAL) sorgusunda
  onu geriye tarayip `node_id`'yi suzmeyi secti ve hic ornegi olmayan bir
  dugumde tum indeksi taradi (0,05 ms -> 539 ms). BRIN siralama saglamaz,
  bu tuzaga dusmez; telemetri zaman sirasiyla eklendigi icin fiziksel
  korelasyon tamdir ve indeks 24 kB'tir (B-tree: ~20 MB).
- ``gpu_telemetry (run_id, ts)`` (tek kolonlu ``run_id`` indeksinin yerine):
  kosu telemetrisi hep zaman sirasi ya da zaman penceresiyle okunur (kosu
  penceresi, enerji ozeti). Tek kolonlu indeksle kosunun TUM ornekleri
  okunup pencere sonra uygulaniyordu (58 ms); bilesik indeksle 0,1 ms.
- ``training_logs (run_id, seq)``: log yoklamasi `seq > after_seq ORDER BY
  seq`, her log satirinda `max(seq)` ve kirpma `ORDER BY seq DESC OFFSET`
  hep `seq` ile calisir; mevcut indeks `(run_id, ts)`. Plan: kosunun tum
  satirlari icin bitmap tarama + siralama (yoklama 4,4 ms; her log satirinda
  max 1,5 ms). Indeksle: aralik taramasi (3,2 ms) / tek satirlik geriye
  tarama (< 0,3 ms). Benzersiz DEGIL: esanli ingest'te yinelenen `seq`
  olusmus olabilir ve benzersiz indeks bu durumda migration'i dusururdu.

Buyuk tablolarda yazmayi kilitlememek icin indeksler CONCURRENTLY
olusturulur (islem blogu disinda).

Revision ID: 0019_perf_indexes
"""

from __future__ import annotations

from alembic import op

revision: str = "0019_perf_indexes"
down_revision: str | None = "0018_accuracy_rag"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.get_context().autocommit_block():
        op.create_index(
            "ix_gpu_telemetry_ts_brin",
            "gpu_telemetry",
            ["ts"],
            postgresql_using="brin",
            postgresql_concurrently=True,
            if_not_exists=True,
        )
        op.create_index(
            "ix_gpu_telemetry_run_ts",
            "gpu_telemetry",
            ["run_id", "ts"],
            postgresql_concurrently=True,
            if_not_exists=True,
        )
        op.drop_index(
            "ix_gpu_telemetry_run_id",
            table_name="gpu_telemetry",
            postgresql_concurrently=True,
            if_exists=True,
        )
        op.create_index(
            "ix_training_logs_run_seq",
            "training_logs",
            ["run_id", "seq"],
            postgresql_concurrently=True,
            if_not_exists=True,
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.drop_index(
            "ix_training_logs_run_seq",
            table_name="training_logs",
            postgresql_concurrently=True,
            if_exists=True,
        )
        op.create_index(
            "ix_gpu_telemetry_run_id",
            "gpu_telemetry",
            ["run_id"],
            postgresql_concurrently=True,
            if_not_exists=True,
        )
        op.drop_index(
            "ix_gpu_telemetry_run_ts",
            table_name="gpu_telemetry",
            postgresql_concurrently=True,
            if_exists=True,
        )
        op.drop_index(
            "ix_gpu_telemetry_ts_brin",
            table_name="gpu_telemetry",
            postgresql_concurrently=True,
            if_exists=True,
        )
