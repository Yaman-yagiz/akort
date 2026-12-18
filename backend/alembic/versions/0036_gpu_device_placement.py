"""Card selection and placement on a machine with more than one GPU.

The job container took all cards and the model was pinned to card 0; the memory
ledger, telemetry and the preflight assumed a single card (services/gpu_devices).

- `training_jobs.requested_device_index`: the card the user asked for (empty = Automatic).
- `training_runs.device_index`: the card the run actually ran on.
- `inference_sessions.requested_device_index` / `device_index`: request and placement.
- `memory_reservations.requested_device_index` / `device_index`: the ledger's decision.
- `gpu_telemetry.device_index`: which card the sample was read from.

An empty `device_index` is an old record or the card is unknown; it counts as card 0.

Revision ID: 0036_gpu_device_placement
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0036_gpu_device_placement"
down_revision: str | None = "0035_peak_memory_method"
branch_labels = None
depends_on = None

COLUMNS: tuple[tuple[str, str], ...] = (
    ("training_jobs", "requested_device_index"),
    ("training_runs", "device_index"),
    ("inference_sessions", "requested_device_index"),
    ("inference_sessions", "device_index"),
    ("memory_reservations", "requested_device_index"),
    ("memory_reservations", "device_index"),
    ("gpu_telemetry", "device_index"),
)


def upgrade() -> None:
    for table, column in COLUMNS:
        op.add_column(table, sa.Column(column, sa.Integer(), nullable=True))


def downgrade() -> None:
    for table, column in reversed(COLUMNS):
        op.drop_column(table, column)
