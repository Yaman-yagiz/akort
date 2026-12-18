"""Dataset modality from the format: `text` records with a tabular/image/audio format are fixed.

Every format belongs to a single modality (`schemas/dataset.FORMAT_MODALITY`).
The modality used to be taken independently of the format, with `text` as the
default; tabular datasets pulled from a remote source (Kaggle) were stored as
`text`. The training preflight always rejected these datasets with `modality_mismatch`.

Only rows whose modality conflicts with their format are updated; the downgrade
does not change the data because it cannot know the old (conflicting) value.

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
    """Data fix; there is no schema change to undo."""
