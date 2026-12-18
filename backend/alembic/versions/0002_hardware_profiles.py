"""hardware profile, GQA and real measurement fields

- `base_models.num_key_value_heads`: number of GQA heads (for the KV cache estimate)
- `compute_nodes.*`: compute backend, unified memory, measurement source
- `training_jobs.hardware_profile_key`: the hardware the capacity estimate was made for

Reversible: all changes are column additions.

Revision ID: 76bdc1a7dd53
Revises: 0001_initial
Create Date: 2026-09-19 03:20:15.616559

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = '0002_hardware'
down_revision: str | None = '0001_initial'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('base_models', sa.Column('num_key_value_heads', sa.Integer(), nullable=True))
    # server_default is required for existing rows; it is removed afterwards.
    op.add_column(
        'compute_nodes',
        sa.Column('backend', sa.String(length=16), nullable=False, server_default='cuda'),
    )
    op.add_column(
        'compute_nodes',
        sa.Column(
            'unified_memory', sa.Boolean(), nullable=False, server_default=sa.false()
        ),
    )
    op.add_column('compute_nodes', sa.Column('accelerator_memory_mb', sa.Integer(), nullable=True))
    op.add_column('compute_nodes', sa.Column('platform', sa.String(length=160), nullable=True))
    op.add_column('compute_nodes', sa.Column('hardware_profile_key', sa.String(length=80), nullable=True))
    op.add_column(
        'compute_nodes',
        sa.Column(
            'metrics_source', sa.String(length=20), nullable=False,
            server_default='container',
        ),
    )
    op.add_column('training_jobs', sa.Column('hardware_profile_key', sa.String(length=80), nullable=True))


    op.alter_column('compute_nodes', 'backend', server_default=None)
    op.alter_column('compute_nodes', 'unified_memory', server_default=None)
    op.alter_column('compute_nodes', 'metrics_source', server_default=None)


def downgrade() -> None:
    op.drop_column('training_jobs', 'hardware_profile_key')
    op.drop_column('compute_nodes', 'metrics_source')
    op.drop_column('compute_nodes', 'hardware_profile_key')
    op.drop_column('compute_nodes', 'platform')
    op.drop_column('compute_nodes', 'accelerator_memory_mb')
    op.drop_column('compute_nodes', 'unified_memory')
    op.drop_column('compute_nodes', 'backend')
    op.drop_column('base_models', 'num_key_value_heads')
