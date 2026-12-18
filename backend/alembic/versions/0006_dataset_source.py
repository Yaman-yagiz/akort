"""dataset origin (upload / huggingface / kaggle)

Datasets kept NO source information at all: every record looked as if it had
been uploaded by hand. The dataset card and the model card could not answer
"where did this data come from"; once data pulled from outside is added, this
gap turns directly into a loss of provenance.

Revision ID: 0006_ds_source
Revises: 0005_gpu_util
Create Date: 2026-09-19 23:10:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006_ds_source"
down_revision: str | None = "0005_gpu_util"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "datasets",
        sa.Column(
            "source_type",
            sa.String(length=20),
            nullable=False,
            server_default="upload",
        ),
    )
    # Identity of the remote source, e.g. `stanfordnlp/imdb`, `heptapod/titanic`.
    op.add_column("datasets", sa.Column("source_ref", sa.String(length=300), nullable=True))
    # Revision, config, split, file name, field mapping: whatever was chosen is
    # written down for reproducibility.
    op.add_column(
        "datasets",
        sa.Column(
            "source_meta_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="{}",
        ),
    )


def downgrade() -> None:
    op.drop_column("datasets", "source_meta_json")
    op.drop_column("datasets", "source_ref")
    op.drop_column("datasets", "source_type")
