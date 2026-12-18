"""Split determinism and leakage scan tests (Section 6.5)."""

from __future__ import annotations

from app.services.dataset_leakage import (
    jaccard,
    normalize_text,
    scan_internal_duplicates,
    scan_leakage,
    shingles,
)
from app.services.dataset_split import (
    SplitConfig,
    assign_splits,
    compute_content_hash,
    compute_split_hash,
    row_key,
)


def rows(count: int = 60) -> list[dict]:
    return [
        {"text": f"ornek kayit numarasi {i} icin uzun bir cumle", "label": "a" if i % 3 else "b"}
        for i in range(count)
    ]


def test_split_is_deterministic() -> None:
    config = SplitConfig()
    first, _ = assign_splits(rows(), config)
    second, _ = assign_splits(rows(), SplitConfig())
    assert first == second


def test_split_changes_with_seed() -> None:
    first, _ = assign_splits(rows(), SplitConfig(seed=1))
    second, _ = assign_splits(rows(), SplitConfig(seed=2))
    assert first != second


def test_split_is_independent_of_row_order() -> None:
    data = rows()
    shuffled = list(reversed(data))
    first, _ = assign_splits(data, SplitConfig())
    second, _ = assign_splits(shuffled, SplitConfig())
    mapping_first = {row_key(row): split for row, split in zip(data, first, strict=True)}
    mapping_second = {row_key(row): split for row, split in zip(shuffled, second, strict=True)}
    assert mapping_first == mapping_second


def test_split_hash_stable_and_sensitive() -> None:
    data = rows()
    config = SplitConfig()
    assignments, _ = assign_splits(data, config)
    hash_a = compute_split_hash(data, assignments, config)
    hash_b = compute_split_hash(data, assignments, config)
    assert hash_a == hash_b

    other_config = SplitConfig(seed=99)
    other_assignments, _ = assign_splits(data, other_config)
    assert compute_split_hash(data, other_assignments, other_config) != hash_a


def test_content_hash_ignores_order() -> None:
    data = rows()
    assert compute_content_hash(data) == compute_content_hash(list(reversed(data)))


def test_content_hash_changes_with_content() -> None:
    data = rows()
    changed = [*data[:-1], {"text": "tamamen farkli bir kayit", "label": "b"}]
    assert compute_content_hash(data) != compute_content_hash(changed)


def test_stratified_split_preserves_classes() -> None:
    data = [{"text": f"kayit {i}", "label": "nadir" if i < 6 else "yaygin"} for i in range(120)]
    assignments, summary = assign_splits(data, SplitConfig(stratify_by="label"))
    train_rare = sum(
        1
        for row, split in zip(data, assignments, strict=True)
        if row["label"] == "nadir" and split == "train"
    )
    assert train_rare >= 1
    assert summary["counts"]["train"] > summary["counts"]["test"]


def test_group_split_keeps_group_together() -> None:
    data = [{"text": f"kayit {i}", "speaker_id": f"spk{i % 5}"} for i in range(50)]
    assignments, _ = assign_splits(data, SplitConfig(group_by="speaker_id"))
    by_speaker: dict[str, set[str]] = {}
    for row, split in zip(data, assignments, strict=True):
        by_speaker.setdefault(row["speaker_id"], set()).add(split)
    assert all(len(splits) == 1 for splits in by_speaker.values())


def test_normalization_and_shingles() -> None:
    assert normalize_text("Merhaba, DÜNYA!") == "merhaba dünya"
    assert shingles("bir iki uc dort bes alti", 5) == {
        "bir iki uc dort bes",
        "iki uc dort bes alti",
    }
    assert jaccard({"a", "b"}, {"a", "c"}) == 1 / 3


def test_turkish_capitals_fold_to_the_same_text() -> None:
    """`casefold()` turned "İ" into "i" + U+0307 and the punctuation filter split it.

    "İSTANBUL" became "i stanbul" and did not match "istanbul"; "IRMAK" did not
    match "ırmak". The scan now folds exactly like the answer metrics.
    """
    assert normalize_text("İSTANBUL") == normalize_text("istanbul") == "istanbul"
    assert normalize_text("IRMAK") == normalize_text("ırmak")
    assert normalize_text("IŞIK") == normalize_text("Işık")
    assert normalize_text("İzmir'de") == "izmir de"
    assert "\u0307" not in normalize_text("İSTANBUL İZMİR")


def test_text_lowercased_by_python_or_javascript_folds_too() -> None:
    """`"İ".lower()` (and JavaScript's `toLowerCase`) leave "i" + U+0307 in the text.

    A dataset lowercased by such a tool carries the combining dot; it must not
    split the word either.
    """
    assert "İSTANBUL".lower() == "i\u0307stanbul"
    assert normalize_text("İSTANBUL".lower()) == "istanbul"


def test_leakage_scan_and_answer_metrics_share_one_normalization() -> None:
    from app.services import metrics_compute as mc

    for text in ("İSTANBUL", "Işık", "IRMAK", "Merhaba, DÜNYA!", "Straße", "  çok   boşluk  "):
        assert normalize_text(text) == mc.normalize_text(text)


def test_leakage_finds_a_test_row_that_differs_only_in_turkish_case() -> None:
    upper = (
        "İSTANBUL İZMİR VE IĞDIR ARASINDAKİ IRMAK HATTI İLKBAHARDA TAŞAR "
        "VE İŞÇİLER IŞIKLARI KAPATIR"
    )
    lower = (
        "istanbul izmir ve ığdır arasındaki ırmak hattı ilkbaharda taşar "
        "ve işçiler ışıkları kapatır"
    )
    train = [{"text": f"egitim kaydi {i} tamamen farkli icerik"} for i in range(20)]
    data = [*train, {"text": upper}, {"text": lower}]
    # The upper-case row is in train, the lower-case one in test.
    assignments = ["train"] * 21 + ["test"]
    result = scan_leakage(data, assignments, threshold=0.8)
    assert result["leaked_eval_count"] == 1
    assert result["pairs"][0]["similarity"] == 1.0


def test_leakage_detects_injected_duplicate() -> None:
    """A deliberate train/test overlap produces a warning (Phase 2 acceptance criterion)."""
    data = rows(40)
    duplicate = dict(data[0])
    data.append(duplicate)
    assignments = ["train"] * 40 + ["test"]
    result = scan_leakage(data, assignments, threshold=0.8)
    assert result["pair_count"] >= 1
    assert result["leaked_eval_count"] == 1
    assert result["pairs"][0]["eval_split"] == "test"


def test_leakage_absent_for_distinct_rows() -> None:
    train = [{"text": f"egitim kaydi {i} tamamen farkli icerik"} for i in range(20)]
    evaluation = [{"text": f"degerlendirme ornegi {i} baska konu"} for i in range(5)]
    data = train + evaluation
    assignments = ["train"] * 20 + ["test"] * 5
    assert scan_leakage(data, assignments)["pair_count"] == 0


def test_internal_duplicates_counted() -> None:
    data = [{"text": "ayni kayit"}, {"text": "ayni kayit"}, {"text": "farkli kayit"}]
    result = scan_internal_duplicates(data)
    assert result["exact_duplicate_count"] == 1
