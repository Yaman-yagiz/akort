"""Etiketleme yonergesi, altin ornekler ve yargic referans kumesi.

Uc sey ekler:

- `label_projects.guideline_md`: etiketleyiciye gosterilen yonerge.
  Yazili olmayan bir yonerge, her etiketleyicinin kafasindaki farkli
  bir yonergedir.
- `label_tasks.is_golden` + `expected_value_json`: dogru cevabi bilinen
  gorevler. Kuyruga siradan ayirt edilemeyecek sekilde karisir.
- `label_projects.source_eval_run_id`: yargic gecerliligi icin uretilen
  projelerin hangi degerlendirmeden geldigi. Kappa'nin AYNI ornekler
  uzerinde hesaplanabilmesi icin gereklidir.

Revision ID: 0014_labeling_guideline
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0014_labeling_guideline"
down_revision: str | None = "0013_init_from_model_version"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("label_projects", sa.Column("guideline_md", sa.Text(), nullable=True))
    op.add_column(
        "label_projects",
        sa.Column("source_eval_run_id", sa.Uuid(as_uuid=True), nullable=True),
    )
    op.create_index(
        "ix_label_projects_source_eval_run_id",
        "label_projects",
        ["source_eval_run_id"],
    )
    op.create_foreign_key(
        "fk_label_projects_source_eval_run_id",
        "label_projects",
        "evaluation_runs",
        ["source_eval_run_id"],
        ["id"],
        ondelete="SET NULL",
    )

    # Mevcut satirlar icin varsayilan sunucu tarafinda verilir; sonra
    # kaldirilir ki uygulama katmani tek dogruluk kaynagi kalsin.
    op.add_column(
        "label_tasks",
        sa.Column("is_golden", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.alter_column("label_tasks", "is_golden", server_default=None)
    op.add_column(
        "label_tasks",
        sa.Column(
            "expected_value_json",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
    )
    op.alter_column("label_tasks", "expected_value_json", server_default=None)


def downgrade() -> None:
    op.drop_column("label_tasks", "expected_value_json")
    op.drop_column("label_tasks", "is_golden")
    op.drop_constraint("fk_label_projects_source_eval_run_id", "label_projects", type_="foreignkey")
    op.drop_index("ix_label_projects_source_eval_run_id", table_name="label_projects")
    op.drop_column("label_projects", "source_eval_run_id")
    op.drop_column("label_projects", "guideline_md")
