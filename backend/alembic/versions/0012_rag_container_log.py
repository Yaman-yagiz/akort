"""RAG konteyner ciktisi: indeks ve degerlendirme kayitlarinda saklanir.

RAG isleri arkalarinda bir `TrainingRun` tasimaz; bu yuzden konteynerin
olay ucu onlari 404 ile reddediyordu ve konteynerin soyledigi hicbir sey
veritabanina ulasmiyordu. Basarili kosularda cikti tamamen atiliyor,
basarisizlarda yalnizca son satirlar hata mesajina sikistiriliyordu.

Kurtarilan bilgi tek basina bir sutun degerindedir: reranker'in hic
calismadigi (B7) bu yuzden haftalarca gorulmedi.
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
