"""Imaj adlari urun adiyla: `mtp/*` -> `davinci/*` (training_templates.image_ref).

Veritabaninda imaj adi tasiyan TEK kalici alan `training_templates.image_ref`
kolonudur. Bu tablo kod registry'sinin (`app/templates/`) yansimasidir ve
her tohumlamada (`RUN_SEED`, `python -m app.cli sync-templates`) koddan
yeniden yazilir; tohumlama kapali bir kurulumda ise eski ad kalirdi. Bu
migration o boslugu kapatir.

Calisma aninda imaj HER ZAMAN kod registry'sinden cozulur (`runner._snapshot`
-> `get_template(...).image_ref`; export ve RAG imajlari da koddadir), bu
yuzden kuyruktaki isler de yeni adla baslar. Kosularin repro paketlerinde ve
ortam parmak izlerinde yazili ESKI imaj adi DEGISTIRILMEZ: o, kosunun
GERCEKTEN kullandigi etiketin kaydidir (kanit, S3'teki artifact).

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
    # substr 1 tabanlidir: onekin hemen arkasindan baslar.
    op.execute(
        "UPDATE training_templates "
        f"SET image_ref = '{new}' || substr(image_ref, {len(old) + 1}) "
        f"WHERE image_ref LIKE '{old}%'"
    )


def upgrade() -> None:
    _rename(OLD_PREFIX, NEW_PREFIX)


def downgrade() -> None:
    _rename(NEW_PREFIX, OLD_PREFIX)
