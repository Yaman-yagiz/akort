"""Local models: source, weights format and size in the base model catalog (GitHub #4).

- `source`: hf (Hugging Face Hub; all existing records) | local (model directory
  on the server) | ollama (Ollama store) | upload (uploaded from the browser).
- `weights_format`: hf (safetensors folder) | gguf (served with llama.cpp).
- `weights_bytes`: total size of the weight files; for GGUF the session's memory
  estimate is made from it (bytes per parameter of quantized weights are not fixed).
- `weights_quantization`: the GGUF quantization (Q4_K_M ...) or the
  `quantization_config` method of the HF folder.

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
    # server_default is needed for existing rows; removed afterwards (the ORM writes the default).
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
