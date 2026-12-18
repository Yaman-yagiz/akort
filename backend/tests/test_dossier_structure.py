"""Protection of the dossier structure against hand-maintained mapping errors."""

from __future__ import annotations

from app.models.dataset import DatasetVersion
from app.services import dataset_facts, datasheet, dossier


def test_every_nist_entry_points_at_an_item_that_exists() -> None:
    """The NIST mapping is a hand-written list; if an item were renamed the
    mapping would silently break."""
    ids = {item.id for item in dossier.ITEMS} | {"promotion"}
    for entry in dossier.NIST_MAP:
        for item_id in entry["items"]:
            assert item_id in ids, f"{entry['subcategory']} -> {item_id} missing"


def test_every_annex_question_points_at_a_real_item() -> None:
    ids = {item.id for item in dossier.ITEMS}
    for question in (*datasheet.QUESTIONS, *dossier.DECLARATION_QUESTIONS):
        if question.annex_xi:
            assert question.annex_xi in ids, question.key


def test_item_ids_are_unique() -> None:
    ids = [item.id for item in dossier.ITEMS]
    assert len(ids) == len(set(ids))


def _version(stats: dict) -> DatasetVersion:
    return DatasetVersion(version_no=1, status="ready", stats_json=stats)


def test_leakage_is_read_from_the_key_the_pipeline_writes() -> None:
    """The model card read `stats["leakage_pairs"]`; that key does NOT EXIST.

    The card of a model trained on data with detected leakage never showed the
    warning. A single reader reads the real key.
    """
    version = _version({"leakage": {"pair_count": 9, "method": "minhash-lsh"}})
    assert dataset_facts.leakage_pairs(version) == 9
    assert dataset_facts.leakage(version)["measured"] is True


def test_an_unscanned_dataset_is_not_reported_as_clean() -> None:
    """Zero pairs and "not scanned" are not the same thing."""
    assert dataset_facts.leakage(_version({}))["measured"] is False
    clean = dataset_facts.leakage(_version({"leakage": {"pair_count": 0}}))
    assert clean["measured"] is True
    assert clean["pair_count"] == 0


def test_label_distribution_is_read_from_the_aggregate_block() -> None:
    version = _version({"aggregate": {"label_distribution": {"a": 3, "b": 1}}})
    assert dataset_facts.label_distribution(version) == {"a": 3, "b": 1}
    assert dataset_facts.class_balance(version)["minority_ratio"] == 0.25


def test_no_module_reads_the_stats_keys_that_do_not_exist() -> None:
    """Broken keys must never be written again."""
    from pathlib import Path

    root = Path(dossier.__file__).resolve().parent
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for wrong in ('get("leakage_pairs")', 'stats.get("label_distribution")'):
            assert wrong not in text, f"{path.name} reads {wrong}"
