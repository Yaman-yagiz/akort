"""Sir referansinda ortam degiskeni adi istege bagli.

Ortam degiskeni yedegi yalnizca Hugging Face indirme token'inda vardir
(`HF_TOKEN`). Yayin token'i (`hf_publish_token`) ve Kaggle token'i icin bir
yedek yoktur; satir ilk kez arayuzden yazilirken `env_var` bos kaliyor ve
NOT NULL kisiti kaydi 500 hatasiyla reddediyordu. Var olmayan bir degisken
adini (`KAGGLE_TOKEN`) gostermek de yaniltiyordu: yonetilen (managed) ve
yedegi olmayan sirlarin `env_var` degeri temizlenir.

Revision ID: 0027_secret_env_var_nullable
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0027_secret_env_var_nullable"
down_revision: str | None = "0026_mfa"
branch_labels = None
depends_on = None

# Ortam degiskeni yedegi olan yonetilen sirlar (services/credentials._env_fallback).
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
