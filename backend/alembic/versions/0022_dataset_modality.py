"""Veri seti modalitesi formattan: tablo/gorsel/ses formatli `text` kayitlar duzeltilir.

Her format tek bir modaliteye aittir (`schemas/dataset.FORMAT_MODALITY`).
Modalite eskiden formattan bagimsiz alindi ve varsayilani `text` idi; uzak
kaynaktan (Kaggle) alinan tablo veri setleri `text` olarak kaydedildi. Egitim
on-ucusu bu veri setlerini `modality_mismatch` ile hep reddetti.

Yalnizca modalitesi formatiyla celisen satirlar guncellenir; geri alma
eski (celisen) degeri bilemeyecegi icin veriyi degistirmez.

Revision ID: 0022_dataset_modality
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0022_dataset_modality"
down_revision: str | None = "0021_training_backend"
branch_labels = None
depends_on = None

FORMAT_MODALITY = {
    "asr-manifest": "audio",
    "audio-classification": "audio",
    "image-classification": "image",
    "tabular": "tabular",
}


def upgrade() -> None:
    for dataset_format, modality in FORMAT_MODALITY.items():
        op.execute(
            sa.text(
                "UPDATE datasets SET modality = :modality "
                "WHERE dataset_format = :dataset_format AND modality <> :modality"
            ).bindparams(modality=modality, dataset_format=dataset_format)
        )
    op.execute(
        sa.text(
            "UPDATE datasets SET modality = 'text' "
            "WHERE dataset_format NOT IN :formats AND modality <> 'text'"
        ).bindparams(sa.bindparam("formats", value=tuple(FORMAT_MODALITY), expanding=True))
    )


def downgrade() -> None:
    """Veri duzeltmesi; geri alinacak sema degisikligi yok."""
