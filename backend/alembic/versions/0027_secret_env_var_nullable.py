"""The environment variable name in a secret reference is optional.

Only the Hugging Face download token has an environment variable fallback
(`HF_TOKEN`). The publish token (`hf_publish_token`) and the Kaggle token have
no fallback; when the row was first written from the UI `env_var` stayed empty
and the NOT NULL constraint rejected the record with a 500 error. Showing a
variable name that does not exist (`KAGGLE_TOKEN`) was misleading too: the
`env_var` value of managed secrets without a fallback is cleared.

Revision ID: 0027_secret_env_var_nullable
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0027_secret_env_var_nullable"
down_revision: str | None = "0026_mfa"
branch_labels = None
depends_on = None

# Managed secrets that have an environment variable fallback (services/credentials._env_fallback).
_ENV_BACKED = ("hf_token",)


def upgrade() -> None:
    op.alter_column(
        "secret_references", "env_var", existing_type=sa.String(length=120), nullable=True
    )
    op.execute(
        sa.text(
            "UPDATE secret_references SET env_var = NULL "
            "WHERE provider = 'managed' AND name NOT IN :backed"
        ).bindparams(sa.bindparam("backed", value=_ENV_BACKED, expanding=True))
    )


def downgrade() -> None:
    op.execute("UPDATE secret_references SET env_var = upper(name) WHERE env_var IS NULL")
    op.alter_column(
        "secret_references", "env_var", existing_type=sa.String(length=120), nullable=False
    )
