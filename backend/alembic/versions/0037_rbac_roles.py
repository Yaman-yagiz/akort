"""RBAC: yetki tabanli roller, proje rolleri ve ozel roller (app/core/permissions.py).

- `roles`: `scope` (global | project), `title`, `permissions` (ozel rolun yetkileri;
  hazir rollerin yetkileri koddadir), `is_builtin`, `read_only`. Ad artik kapsam
  icinde tekildir (`viewer` hem kuresel hem proje rolu).
- Hazir roller eklenir: kuresel admin, security_auditor, operator, researcher,
  viewer; proje owner, maintainer, contributor, approver, viewer.
- `project_members.role`: eski degerler proje rollerine cevrilir. `admin` sahip;
  `researcher` / `member` katkici, ancak kuresel rolleri yalnizca izleyici olan
  hesap izleyici (eskiden yazamiyordu, yazamamaya devam eder).
- Projeyi olusturan ve uyeligi olmayan kullaniciya sahip uyeligi yazilir (eskiden
  erisimi `created_by_id` ile taniniyordu).

Revision ID: 0037_rbac_roles
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0037_rbac_roles"
down_revision: str | None = "0036_gpu_device_placement"
branch_labels = None
depends_on = None

# Hazir roller (ad, kapsam, baslik, aciklama, salt okunur). Yetkileri
# app/core/permissions.py'dedir; burada yalnizca kayitlari acilir.
BUILTIN = (
    ("admin", "global", "Yonetici", "Butun yetkiler, butun projelerde.", False),
    (
        "security_auditor",
        "global",
        "Guvenlik denetcisi",
        "Denetim kayitlari, kullanicilar ve roller; butun projeleri salt okunur gorur.",
        True,
    ),
    (
        "operator",
        "global",
        "Platform operatoru",
        "Altyapi, model katalogu, sirlar ve webhook'lar; proje verisine uyeligiyle erisir.",
        False,
    ),
    (
        "researcher",
        "global",
        "Arastirmaci",
        "Proje olusturur; uye oldugu projelerde proje rolu kadar yetkilidir.",
        False,
    ),
    (
        "viewer",
        "global",
        "Izleyici",
        "Salt okunur hesap: uye oldugu projeleri okur, proje rolunden bagimsiz yazamaz.",
        True,
    ),
    (
        "owner",
        "project",
        "Sahip",
        "Projede her sey: uyeler, arsiv, silme. Iki kisi kurali ve kota yoneticidedir.",
        False,
    ),
    (
        "maintainer",
        "project",
        "Bakimci",
        "Icerik yonetimi: silme, asama yukseltme, onay, yayin; uyeleri yonetemez.",
        False,
    ),
    (
        "contributor",
        "project",
        "Katkici",
        "Veri, etiketleme, egitim, degerlendirme, disa aktarim ve oturum; silme ve onay yok.",
        False,
    ),
    (
        "approver",
        "project",
        "Onaylayici",
        "Projeyi okur ve onay isteklerini karara baglar (dort goz).",
        False,
    ),
    ("viewer", "project", "Izleyici", "Projeyi salt okunur gorur.", False),
)


def upgrade() -> None:
    op.add_column(
        "roles",
        sa.Column("scope", sa.String(length=16), nullable=False, server_default="global"),
    )
    op.add_column("roles", sa.Column("title", sa.String(length=80), nullable=True))
    op.add_column(
        "roles",
        sa.Column(
            "permissions",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
    )
    op.add_column(
        "roles", sa.Column("is_builtin", sa.Boolean(), nullable=False, server_default=sa.false())
    )
    op.add_column(
        "roles", sa.Column("read_only", sa.Boolean(), nullable=False, server_default=sa.false())
    )
    bind = op.get_bind()
    # Adin tekilligi kaldirilir; kisitin adi kurulumdan kuruluma degisebilir
    # (adlandirma kurali `uq_roles_name`, eski veritabaninda `roles_name_key`).
    inspector = sa.inspect(bind)
    for constraint in inspector.get_unique_constraints("roles"):
        if constraint["column_names"] == ["name"] and constraint["name"]:
            op.drop_constraint(constraint["name"], "roles", type_="unique")
    for index in inspector.get_indexes("roles"):
        if index["column_names"] == ["name"] and index.get("unique") and index["name"]:
            op.drop_index(index["name"], table_name="roles")
    op.create_unique_constraint("uq_roles_scope_name", "roles", ["scope", "name"])

    now = datetime.now(UTC)
    roles = sa.table(
        "roles",
        sa.column("id", sa.Uuid()),
        sa.column("name", sa.String()),
        sa.column("scope", sa.String()),
        sa.column("title", sa.String()),
        sa.column("description", sa.Text()),
        sa.column("is_builtin", sa.Boolean()),
        sa.column("read_only", sa.Boolean()),
        sa.column("created_at", sa.DateTime(timezone=True)),
        sa.column("updated_at", sa.DateTime(timezone=True)),
    )
    existing = {
        (row.scope, row.name)
        for row in bind.execute(sa.text("SELECT scope, name FROM roles")).mappings()
    }
    for name, scope, title, description, read_only in BUILTIN:
        if (scope, name) in existing:
            bind.execute(
                sa.text(
                    "UPDATE roles SET title = :title, description = :description, "
                    "is_builtin = true, read_only = :read_only "
                    "WHERE scope = :scope AND name = :name"
                ),
                {
                    "title": title,
                    "description": description,
                    "read_only": read_only,
                    "scope": scope,
                    "name": name,
                },
            )
        else:
            bind.execute(
                roles.insert().values(
                    id=uuid.uuid4(),
                    name=name,
                    scope=scope,
                    title=title,
                    description=description,
                    is_builtin=True,
                    read_only=read_only,
                    created_at=now,
                    updated_at=now,
                )
            )

    # Eski uyelik degerleri -> proje rolleri. Kuresel rolleri yalnizca izleyici
    # olan hesap (eskiden yazamiyordu) izleyici olur.
    bind.execute(
        sa.text(
            """
            UPDATE project_members AS pm SET role = 'viewer'
            WHERE pm.role IN ('researcher', 'member', 'viewer')
              AND NOT EXISTS (
                SELECT 1 FROM user_roles ur JOIN roles r ON r.id = ur.role_id
                WHERE ur.user_id = pm.user_id AND r.name <> 'viewer'
              )
            """
        )
    )
    bind.execute(
        sa.text(
            "UPDATE project_members SET role = 'contributor' "
            "WHERE role IN ('researcher', 'member')"
        )
    )
    bind.execute(sa.text("UPDATE project_members SET role = 'owner' WHERE role = 'admin'"))
    # Bilinmeyen eski deger kalmasin: katkici.
    bind.execute(
        sa.text(
            "UPDATE project_members SET role = 'contributor' WHERE role NOT IN "
            "('owner', 'maintainer', 'contributor', 'approver', 'viewer')"
        )
    )
    # Olusturana sahip uyeligi (eskiden erisim `created_by_id` ile taniniyordu).
    for row in bind.execute(
        sa.text(
            """
            SELECT p.id AS project_id, p.created_by_id AS user_id FROM projects p
            WHERE p.created_by_id IS NOT NULL AND NOT EXISTS (
              SELECT 1 FROM project_members pm
              WHERE pm.project_id = p.id AND pm.user_id = p.created_by_id
            )
            """
        )
    ).mappings():
        bind.execute(
            sa.text(
                "INSERT INTO project_members (id, project_id, user_id, role, created_at, updated_at) "
                "VALUES (:id, :project_id, :user_id, 'owner', :now, :now)"
            ),
            {"id": uuid.uuid4(), "project_id": row["project_id"], "user_id": row["user_id"], "now": now},
        )


def downgrade() -> None:
    bind = op.get_bind()
    bind.execute(
        sa.text("UPDATE project_members SET role = 'admin' WHERE role = 'owner'")
    )
    bind.execute(
        sa.text(
            "UPDATE project_members SET role = 'researcher' "
            "WHERE role IN ('maintainer', 'contributor', 'approver', 'viewer')"
        )
    )
    # Kullaniciya verilmis ozel ve yeni kuresel roller eski semada yoktur.
    bind.execute(
        sa.text(
            "DELETE FROM user_roles WHERE role_id IN (SELECT id FROM roles WHERE "
            "scope = 'project' OR name NOT IN ('admin', 'researcher', 'viewer'))"
        )
    )
    bind.execute(
        sa.text(
            "DELETE FROM roles WHERE scope = 'project' OR name NOT IN "
            "('admin', 'researcher', 'viewer')"
        )
    )
    op.drop_constraint("uq_roles_scope_name", "roles", type_="unique")
    op.create_unique_constraint("uq_roles_name", "roles", ["name"])
    op.drop_column("roles", "read_only")
    op.drop_column("roles", "is_builtin")
    op.drop_column("roles", "permissions")
    op.drop_column("roles", "title")
    op.drop_column("roles", "scope")
