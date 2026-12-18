"""Missing indexes for polled and incrementally read queries.

Each index was justified with a query plan (1M telemetry rows, 500k log
rows; EXPLAIN ANALYZE, warm cache):

- BRIN on ``ts`` of ``gpu_telemetry``: the `/infrastructure/telemetry`
  window (no node/run filter) filtered only by `ts`; the `(node_id,
  ts)` index could not be used. Plan: parallel full scan + top-N sort,
  50-68 ms (60 min), ~90 ms for a 24-hour window; grows linearly with the table.
  With BRIN: 0.7 ms (60 min) / 18 ms (24 h, 5000 samples).
  Why not a B-tree: a B-tree on `ts` was tried; for the "LATEST sample of the
  node" query (`node_id = X ORDER BY ts DESC LIMIT 1`, LATERAL) the planner
  chose to scan it backwards and filter on `node_id`, and on a node with no
  samples it scanned the whole index (0.05 ms -> 539 ms). BRIN gives no order,
  so it does not fall into this trap; telemetry is inserted in time order, so
  the physical correlation is perfect and the index is 24 kB (B-tree: ~20 MB).
- ``gpu_telemetry (run_id, ts)`` (replaces the single-column ``run_id`` index):
  run telemetry is always read in time order or by a time window (run
  window, energy summary). With the single-column index ALL samples of the run
  were read and the window was applied afterwards (58 ms); with the composite
  index 0.1 ms.
- ``training_logs (run_id, seq)``: log polling `seq > after_seq ORDER BY
  seq`, `max(seq)` on every log line and trimming with `ORDER BY seq DESC OFFSET`
  all work on `seq`; the existing index is `(run_id, ts)`. Plan: bitmap scan
  + sort over all rows of the run (polling 4.4 ms; max 1.5 ms on every log
  line). With the index: range scan (3.2 ms) / single-row backward
  scan (< 0.3 ms). NOT unique: concurrent ingest may have produced duplicate
  `seq` values, and a unique index would make the migration fail in that case.

Indexes are created CONCURRENTLY (outside a transaction block) so that
writes on large tables are not locked.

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
