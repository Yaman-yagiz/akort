"""Image names follow the product name: `davinci/*` -> `akort/*` (training_templates.image_ref).

Same reasoning as 0020 (`mtp/*` -> `davinci/*`). `training_templates.image_ref` is the
only stored column that holds an image name. It mirrors the code registry
(`app/templates/`) and is rewritten on every seed (`RUN_SEED`,
`python -m app.cli sync-templates`); an install with seeding turned off would keep
the old name without this migration.

At run time the image always comes from the code registry, so queued jobs start with
the new name. Image names recorded in the reproduction packs and environment
fingerprints of past runs are NOT changed: they record the tag a run really used.

Revision ID: 0040_akort_image_names
"""

from __future__ import annotations

from alembic import op

revision: str = "0040_akort_image_names"
down_revision: str | None = "0039_run_post_processed_at"
branch_labels = None
depends_on = None

OLD_PREFIX = "davinci/"
NEW_PREFIX = "akort/"


def _rename(old: str, new: str) -> None:
    # substr is 1-based: start right after the prefix.
    op.execute(
        "UPDATE training_templates "
        f"SET image_ref = '{new}' || substr(image_ref, {len(old) + 1}) "
        f"WHERE image_ref LIKE '{old}%'"
    )


def upgrade() -> None:
    _rename(OLD_PREFIX, NEW_PREFIX)


def downgrade() -> None:
    _rename(NEW_PREFIX, OLD_PREFIX)
