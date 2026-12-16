"""Yerel modeller: taban model katalogunda kaynak, agirlik bicimi ve boyutu (GitHub #4).

- `source`: hf (Hugging Face Hub; var olan butun kayitlar) | local (sunucudaki
  model dizini) | ollama (Ollama deposu) | upload (tarayicidan yuklenen).
- `weights_format`: hf (safetensors klasoru) | gguf (llama.cpp ile sunulur).
- `weights_bytes`: agirlik dosyalarinin toplam boyutu; GGUF'ta oturumun bellek
  tahmini buradan yapilir (nicemlenmis agirligin bayt/parametre degeri sabit degil).
- `weights_quantization`: GGUF'un nicemlemesi (Q4_K_M ...) ya da HF klasorunun
  `quantization_config` yontemi.

Revision ID: 0038_local_models
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0038_local_models"
down_revision: str | None = "0037_rbac_roles"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "base_models",
        sa.Column("source", sa.String(length=16), nullable=False, server_default="hf"),
    )
    op.add_column(
        "base_models",
        sa.Column("weights_format", sa.String(length=16), nullable=False, server_default="hf"),
    )
    # Mevcut satirlar icin server_default zorunlu; sonra kaldirilir (ORM varsayilani yazar).
    op.alter_column("base_models", "source", server_default=None)
    op.alter_column("base_models", "weights_format", server_default=None)
    op.add_column("base_models", sa.Column("weights_bytes", sa.BigInteger(), nullable=True))
    op.add_column(
        "base_models", sa.Column("weights_quantization", sa.String(length=40), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("base_models", "weights_quantization")
    op.drop_column("base_models", "weights_bytes")
    op.drop_column("base_models", "weights_format")
    op.drop_column("base_models", "source")
