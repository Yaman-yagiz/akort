"""Egitimi onceki bir model versiyonunun agirliklarindan baslatma.

SFT -> DPO, LLM hattinin standart adimidir ve platformda iki sablon da
vardi ama BIRLESTIRILEMIYORDU: egitim yalnizca katalogdaki bir taban
modelden baslayabiliyordu.

`resume_from_checkpoint_id` bunun yerine gecemez ve gecmemelidir:

  - devam etmek (resume): AYNI sablon, optimizer/scheduler/adim sayaci
    dahil egitim DURUMU geri yuklenir, kosu kaldigi yerden surer.
  - baslamak (init-from): YALNIZCA agirliklar alinir, optimizer sifirdan
    kurulur, adim sayaci 0'dan baslar, sablon FARKLI olabilir.

Ikisini tek alanda tutmak, "devam ediyorum" sanan kullaniciya sifirdan
egitim kosturmak olurdu.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0013_init_from_model_version"
down_revision: str | None = "0012_rag_container_log"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "training_jobs",
        sa.Column("init_from_model_version_id", sa.Uuid(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_training_jobs_init_from_model_version_id_model_versions",
        "training_jobs",
        "model_versions",
        ["init_from_model_version_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_training_jobs_init_from_model_version_id",
        "training_jobs",
        ["init_from_model_version_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_training_jobs_init_from_model_version_id", table_name="training_jobs")
    op.drop_constraint(
        "fk_training_jobs_init_from_model_version_id_model_versions",
        "training_jobs",
        type_="foreignkey",
    )
    op.drop_column("training_jobs", "init_from_model_version_id")
