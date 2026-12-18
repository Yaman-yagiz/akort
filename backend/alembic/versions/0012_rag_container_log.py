"""RAG container output: stored on the index and evaluation records.

RAG jobs carry no `TrainingRun` behind them; so the container's event
endpoint rejected them with 404 and nothing the container said ever
reached the database. On successful runs the output was discarded entirely,
on failed runs only the last lines were squeezed into the error message.

The recovered information alone is worth a column: that the reranker never
ran at all (B7) went unnoticed for weeks because of this.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012_rag_container_log"
down_revision: str | None = "0011_hyperparameter_sweep"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    for table in ("rag_indexes", "rag_evaluations"):
        op.add_column(table, sa.Column("container_log", sa.Text(), nullable=True))


def downgrade() -> None:
    for table in ("rag_indexes", "rag_evaluations"):
        op.drop_column(table, "container_log")
