"""on WHICH GPU the verification was done

`is_verified_on_this_gpu` was a global flag and came from the seed.
Result: on an Apple Silicon machine the UI said "verified on this GPU"
for 14 models - yet that verification was written for an RTX 4060 and no
measurement had been made on this machine. Selling unmeasured confidence is
in the same class as the made-up metric that Section 0.2 forbids.

Verification is now tied to a GPU name; the "this GPU" claim is only made
when the name matches.

Revision ID: 0007_verified_gpu
Revises: 0006_ds_source
Create Date: 2026-09-19 23:55:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_verified_gpu"
down_revision: str | None = "0006_ds_source"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "base_models",
        sa.Column("verified_gpu_model", sa.String(length=120), nullable=True),
    )
    # Existing "verified" records came from the seed and the target machine
    # was an RTX 4060; the claim is tied to that hardware.
    op.execute(
        "UPDATE base_models SET verified_gpu_model = 'NVIDIA GeForce RTX 4060' "
        "WHERE is_verified_on_this_gpu IS TRUE"
    )


def downgrade() -> None:
    op.drop_column("base_models", "verified_gpu_model")
