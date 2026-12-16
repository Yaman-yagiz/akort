"""Talimat izleme sinamasi: oturuma karsi dil/bicim/uzunluk talimatlari.

Canli (2026-10-04): ince ayarli hukuk modeli "Answer in English." talimatina
hic uymadi; taban model uyuyordu. Sinama seti (services/instruction_probes.py)
oturuma karsi kosulur ve sonucu burada saklanir; taban ile ince ayarli model
ayni setle karsilastirilir.

Revision ID: 0028_instruction_probe_runs
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0028_instruction_probe_runs"
down_revision: str | None = "0027_secret_env_var_nullable"
branch_labels = None
depends_on = None


def _json() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(sa.dialects.postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "instruction_probe_runs",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "session_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("inference_sessions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("session_snapshot_json", _json(), nullable=False),
        sa.Column("probe_set_version", sa.String(40), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("results_json", _json(), nullable=False),
        sa.Column("summary_json", _json(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_by_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index(
        "ix_instruction_probe_runs_project_id", "instruction_probe_runs", ["project_id"]
    )
    op.create_index(
        "ix_instruction_probe_runs_session_id", "instruction_probe_runs", ["session_id"]
    )


def downgrade() -> None:
    op.drop_index("ix_instruction_probe_runs_session_id", table_name="instruction_probe_runs")
    op.drop_index("ix_instruction_probe_runs_project_id", table_name="instruction_probe_runs")
    op.drop_table("instruction_probe_runs")
