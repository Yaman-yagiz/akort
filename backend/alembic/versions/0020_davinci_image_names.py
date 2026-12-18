"""Image names with the product name: `mtp/*` -> `davinci/*` (training_templates.image_ref).

The ONLY persistent field in the database that holds an image name is the
`training_templates.image_ref` column. This table mirrors the code registry
(`app/templates/`) and is rewritten from code on every seed (`RUN_SEED`,
`python -m app.cli sync-templates`); on an install with seeding turned off
the old name would stay. This migration closes that gap.

At run time the image is ALWAYS resolved from the code registry (`runner._snapshot`
-> `get_template(...).image_ref`; the export and RAG images are in code too), so
queued jobs also start with the new name. The OLD image name written in the runs'
repro bundles and environment fingerprints is NOT CHANGED: it is the record of
the tag the run REALLY used (evidence, the artifact in S3).

Revision ID: 0020_davinci_image_names
"""

from __future__ import annotations

from alembic import op

revision: str = "0020_davinci_image_names"
down_revision: str | None = "0019_perf_indexes"
branch_labels = None
depends_on = None

OLD_PREFIX = "mtp/"
NEW_PREFIX = "davinci/"


def _rename(old: str, new: str) -> None:
    # substr is 1-based: it starts right after the prefix.
    op.execute(
        "UPDATE training_templates "
        f"SET image_ref = '{new}' || substr(image_ref, {len(old) + 1}) "
        f"WHERE image_ref LIKE '{old}%'"
    )


def upgrade() -> None:
    _rename(OLD_PREFIX, NEW_PREFIX)


def downgrade() -> None:
    _rename(NEW_PREFIX, OLD_PREFIX)
