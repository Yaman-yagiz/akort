"""veri seti kokeni (upload / huggingface / kaggle)

Veri setlerinde kaynak bilgisi HIC tutulmuyordu: her kayit sanki elle
yuklenmis gibi gorunuyordu. Dataset card ve model card "bu veri nereden
geldi" sorusunu yanitlayamiyordu; disaridan cekilen veri eklendiginde bu
bosluk dogrudan koken (provenance) kaybina donusur.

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
    # Uzak kaynagin kimligi: `stanfordnlp/imdb`, `heptapod/titanic` gibi.
    op.add_column("datasets", sa.Column("source_ref", sa.String(length=300), nullable=True))
    # Revizyon, config, split, dosya adi, alan eslemesi: tekrar uretilebilirlik
    # icin ne secildiyse yazilir.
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
