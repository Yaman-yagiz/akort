"""0025_index_integrity: duplicate keys, reindexing and a single gold set.

In the live database the Alpine (musl) -> Debian (glibc) image switch had left
the text indexes inconsistent: the unique constraint missed duplicates, the
promotion gate returned 500. To reproduce the broken state in the test, the
unique constraint is dropped temporarily and a duplicate is added (all in one
transaction, rolled back).
"""

from __future__ import annotations

import importlib.util
import uuid
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from .conftest import requires_docker

BACKEND = Path(__file__).resolve().parents[1]
REVISION = "0025_index_integrity"


def _migration() -> ModuleType:
    path = BACKEND / "alembic" / "versions" / f"{REVISION}.py"
    spec = importlib.util.spec_from_file_location(REVISION, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_revision_sits_on_the_single_head_chain() -> None:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    script = ScriptDirectory.from_config(config)
    # Later migrations extend the chain; there must be no branch (second head).
    assert len(script.get_heads()) == 1
    assert script.get_revision(REVISION).down_revision == "0024_inference_sessions"


@pytest.mark.integration
@requires_docker
async def test_discovery_finds_the_collated_unique_keys(seeded: dict[str, Any]) -> None:
    module = _migration()
    keys = await _in_rolled_back_transaction(module.unique_text_keys)
    assert ("datasets", ["project_id", "name"]) in keys
    assert ("users", ["email"]) in keys
    # Unique keys without a text column (for example uuid pairs) are out of scope.
    assert all(table != "dataset_files" or "s3_key" in cols for table, cols in keys)


def test_the_model_declares_the_single_gold_index() -> None:
    from app.models.evaluation import EvaluationSuite

    index = next(
        i for i in EvaluationSuite.__table__.indexes if i.name == "uq_evaluation_suites_one_gold"
    )
    assert index.unique
    assert str(index.dialect_options["postgresql"]["where"]) == "is_gold"


async def _in_rolled_back_transaction(work: Any) -> Any:
    """`work(sync_connection)` runs in one transaction and is rolled back at the end."""
    from app.db.session import get_engine

    async with get_engine().connect() as connection:
        transaction = await connection.begin()
        try:
            return await connection.run_sync(work)
        finally:
            await transaction.rollback()


def _insert_dataset(bind: Any, project_id: Any, name: str, created_at: datetime) -> uuid.UUID:
    import sqlalchemy as sa

    dataset_id = uuid.uuid4()
    bind.execute(
        sa.text(
            "INSERT INTO datasets (id, project_id, name, modality, task_type, dataset_format, "
            "classification, tags, deidentified, datasheet_json, created_at, updated_at) VALUES "
            "(:id, :p, :n, 'text', 'text-classification', 'text-classification', 'internal', "
            "'[]', false, '{}', :c, :c)"
        ),
        {"id": dataset_id, "p": project_id, "n": name, "c": created_at},
    )
    return dataset_id


@pytest.mark.integration
@requires_docker
async def test_duplicates_are_renamed_never_deleted(seeded: dict[str, Any]) -> None:
    import sqlalchemy as sa

    module = _migration()
    project_id = seeded["project_id"]
    name = f"kopya-{uuid.uuid4().hex[:6]}"

    def work(bind: Any) -> tuple[dict[str, int], list[tuple[str, str]], int]:
        # The result of a broken index: two rows with the same key.
        bind.execute(sa.text("ALTER TABLE datasets DROP CONSTRAINT uq_datasets_project_id"))
        oldest = _insert_dataset(
            bind, project_id, name, datetime.fromisoformat("2026-09-18T23:36:00+00:00")
        )
        newer = _insert_dataset(
            bind, project_id, name, datetime.fromisoformat("2026-09-26T10:47:00+00:00")
        )
        # In real corruption the index is in place and shows up in discovery; here it
        # was dropped, so the key is given explicitly (discovery is tested separately).
        renamed = module.dedupe_text_keys(bind, [("datasets", ["project_id", "name"])])
        rows = bind.execute(
            sa.text("SELECT id::text, name FROM datasets WHERE id IN (:a, :b) ORDER BY created_at"),
            {"a": oldest, "b": newer},
        ).all()
        # The constraint can be recreated with the same name: no duplicate left.
        bind.execute(
            sa.text(
                "ALTER TABLE datasets ADD CONSTRAINT uq_datasets_project_id "
                "UNIQUE (project_id, name)"
            )
        )
        reindexed = module.reindex_collated(bind)
        return renamed, [(str(r[0]), str(r[1])) for r in rows], reindexed

    renamed, rows, reindexed = await _in_rolled_back_transaction(work)
    assert renamed == {"datasets": 1}
    assert rows[0][1] == name
    assert rows[1][1] == f"{name} (yinelenen 2)"
    assert reindexed > 0


@pytest.mark.integration
@requires_docker
async def test_a_duplicate_without_a_name_column_stops_the_migration(
    seeded: dict[str, Any],
) -> None:
    import sqlalchemy as sa

    module = _migration()

    def work(bind: Any) -> None:
        # Since 0037 the name is unique within the scope (`uq_roles_scope_name`).
        bind.execute(sa.text("ALTER TABLE roles DROP CONSTRAINT uq_roles_scope_name"))
        bind.execute(
            sa.text(
                "INSERT INTO roles (id, name, description, created_at, updated_at) "
                "SELECT gen_random_uuid(), name, description, now(), now() FROM roles LIMIT 1"
            )
        )
        module.dedupe_text_keys(bind, [("roles", ["name"])])

    with pytest.raises(RuntimeError, match=r"roles\(name\)"):
        await _in_rolled_back_transaction(work)


@pytest.mark.integration
@requires_docker
async def test_one_gold_suite_per_project_is_enforced(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    import sqlalchemy as sa
    from app.db.session import session_scope
    from app.models.evaluation import EvaluationSuite
    from app.services import registry
    from sqlalchemy.exc import IntegrityError

    from .test_evaluation_split import _dataset_version

    version_id = await _dataset_version(seeded["project_id"], None)
    ids = []
    for index in range(2):
        created = await client.post(
            "/api/v1/evaluation-suites",
            json={
                "project_id": str(seeded["project_id"]),
                "name": f"gold-{index}-{uuid.uuid4().hex[:4]}",
                "task_type": "text-classification",
                "dataset_version_id": str(version_id),
                "is_gold": True,
            },
            headers=researcher_headers,
        )
        assert created.status_code == 201, created.text
        ids.append(uuid.UUID(created.json()["id"]))

    # A second gold marking through the API removes the old one (the index does not block it).
    async with session_scope() as session:
        golds = (
            (
                await session.execute(
                    sa.select(EvaluationSuite.id).where(
                        EvaluationSuite.project_id == seeded["project_id"],
                        EvaluationSuite.is_gold.is_(True),
                    )
                )
            )
            .scalars()
            .all()
        )
        assert golds == [ids[1]]
        gate_suite = await registry.gold_suite(session, seeded["project_id"])
        assert gate_suite is not None and gate_suite.id == ids[1]
        # A second gold set cannot be written directly in the same project.
        first = await session.get(EvaluationSuite, ids[0])
        assert first is not None
        first.is_gold = True
        with pytest.raises(IntegrityError):
            await session.flush()
        await session.rollback()


@pytest.mark.integration
@requires_docker
async def test_existing_extra_golds_keep_the_oldest(seeded: dict[str, Any]) -> None:
    import sqlalchemy as sa

    from .test_evaluation_split import _dataset_version

    module = _migration()
    version_id = await _dataset_version(seeded["project_id"], None)
    project_id = seeded["project_id"]
    tag = uuid.uuid4().hex[:6]

    def work(bind: Any) -> list[tuple[str, bool]]:
        bind.execute(sa.text("DROP INDEX uq_evaluation_suites_one_gold"))
        bind.execute(
            sa.text("UPDATE evaluation_suites SET is_gold = false WHERE project_id = :p"),
            {"p": project_id},
        )
        for name, created in (
            (f"eski-{tag}", datetime.fromisoformat("2026-09-18T00:00:00+00:00")),
            (f"yeni-{tag}", datetime.fromisoformat("2026-10-01T00:00:00+00:00")),
        ):
            bind.execute(
                sa.text(
                    "INSERT INTO evaluation_suites (id, project_id, name, modality, task_type, "
                    "dataset_version_id, metric_config_json, is_gold, created_at, updated_at) "
                    "VALUES (gen_random_uuid(), :p, :n, 'text', 'text-classification', :v, "
                    "'{}', true, :c, :c)"
                ),
                {"p": project_id, "n": name, "v": version_id, "c": created},
            )
        removed = module.ensure_single_gold(bind)
        assert removed == 1
        rows = bind.execute(
            sa.text(
                "SELECT name, is_gold FROM evaluation_suites "
                "WHERE project_id = :p AND name LIKE :t ORDER BY name"
            ),
            {"p": project_id, "t": f"%-{tag}"},
        ).all()
        return [(str(r[0]), bool(r[1])) for r in rows]

    rows = await _in_rolled_back_transaction(work)
    assert rows == [(f"eski-{tag}", True), (f"yeni-{tag}", False)]


@pytest.mark.integration
@requires_docker
async def test_an_unrecorded_collation_version_is_reindexed_not_refreshed(
    seeded: dict[str, Any],
) -> None:
    """Found live: in a database coming from musl the version is NULL and Postgres
    does not record it later ("invalid collation version change"); the migration
    failed and the API did not start."""
    import sqlalchemy as sa

    module = _migration()

    def work(bind: Any) -> bool:
        bind.execute(
            sa.text(
                "UPDATE pg_database SET datcollversion = NULL WHERE datname = current_database()"
            )
        )
        outdated = module.collation_outdated(bind)
        module.refresh_collation_version(bind)
        return bool(outdated)

    assert await _in_rolled_back_transaction(work) is True
