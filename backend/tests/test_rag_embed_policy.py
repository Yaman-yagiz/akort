"""Gomme konteyneri (training/rag_index/embed.py): onek politikasi ve kesme olcumu.

Konteyner ayri bir image'da calisir; buradaki saf fonksiyonlar dogrudan
dosyadan yuklenip test edilir (model indirilmez).

  - BUG-rag-7: e5 ailesi "passage: " / "query: " oneki ister; embed.py
    metni oneksiz gomuyordu ve e5'i oldugundan kotu olcuyordu.
  - Eksik ozellik: modelin `max_seq_length`'ini asan parcalar SESSIZCE
    kesiliyordu (MiniLM 128 token: 4000 kar. parcalarin %79'u).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

TRAINING = Path(__file__).resolve().parents[2] / "training"


@pytest.fixture(scope="module")
def embed() -> ModuleType:
    # `common.reporter` embed.py'nin kendi bagimliligi; training/ yola eklenir.
    sys.path.insert(0, str(TRAINING))
    try:
        spec = importlib.util.spec_from_file_location(
            "rag_index_embed", TRAINING / "rag_index" / "embed.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(TRAINING))


@pytest.mark.parametrize(
    "model_ref",
    [
        "intfloat/multilingual-e5-small",
        "intfloat/multilingual-e5-base",
        "intfloat/multilingual-e5-large",
        "intfloat/e5-base-v2",
        "intfloat/e5-small",
        "/models/intfloat--multilingual-e5-small",  # katalogdaki yerel yol
    ],
)
def test_e5_models_get_the_e5_policy(embed: ModuleType, model_ref: str) -> None:
    assert embed.resolve_prefix_policy(model_ref) == "e5"


@pytest.mark.parametrize(
    "model_ref",
    [
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
        "BAAI/bge-m3",
        "fkuyumcu/turkish-embedding-v3",
        # Instruct surumleri gorev tanimli ayri bir bicim ister; uydurulmaz.
        "intfloat/multilingual-e5-large-instruct",
        "intfloat/e5-mistral-7b-instruct",
        # "e5" bir kelimenin parcasiysa e5 ailesi degildir.
        "someone/free5-encoder",
        "model-version:2b94a715-0000-0000-0000-000000000000",
    ],
)
def test_other_models_stay_unprefixed(embed: ModuleType, model_ref: str) -> None:
    assert embed.resolve_prefix_policy(model_ref) == "none"


def test_prefixes_depend_on_the_text_role(embed: ModuleType) -> None:
    assert embed.prefix_for("e5", "passage") == "passage: "
    assert embed.prefix_for("e5", "query") == "query: "
    assert embed.prefix_for("none", "passage") == ""
    assert embed.prefix_for("none", "query") == ""


def test_unknown_policy_or_role_is_an_error_not_a_silent_default(embed: ModuleType) -> None:
    with pytest.raises(ValueError):
        embed.prefix_for("bge", "query")
    with pytest.raises(ValueError):
        embed.prefix_for("e5", "document")


class _FakeTokenizer:
    """Kelime basina bir token + [CLS]/[SEP]."""

    def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, list[list[int]]]:
        assert kwargs.get("truncation") is False, "sayim KESMEDEN yapilmali"
        assert kwargs.get("add_special_tokens") is True
        return {"input_ids": [[0] * (len(text.split()) + 2) for text in texts]}


def test_tokens_are_counted_without_truncation(embed: ModuleType) -> None:
    counts = embed.count_tokens(_FakeTokenizer(), ["bir iki uc", "tek", "x " * 300])
    assert counts == [5, 3, 302]


def test_truncation_stats_count_texts_over_the_model_limit(embed: ModuleType) -> None:
    stats = embed.truncation_stats([100, 128, 129, 256, 512], 128)
    assert stats["max_seq_length"] == 128
    assert stats["text_count"] == 5
    assert stats["truncated_count"] == 3  # 129, 256, 512
    assert stats["truncated_ratio"] == 0.6
    assert stats["token_count_max"] == 512
    # Gorulen oran: 1, 1, 128/129, 0.5, 0.25 -> ortalama
    expected = (1 + 1 + 128 / 129 + 0.5 + 0.25) / 5
    assert stats["seen_fraction_mean"] == pytest.approx(expected, abs=1e-4)


def test_unknown_limit_is_reported_as_unmeasured_not_as_zero(embed: ModuleType) -> None:
    """Olculemeyen kesme 0 yazilmaz: 'kesme yok' demek uydurma olurdu."""
    stats = embed.truncation_stats([10, 20], None)
    assert stats["truncated_count"] is None
    assert stats["truncated_ratio"] is None
    assert stats["max_seq_length"] is None


def test_a_hub_reference_that_resolves_to_a_local_directory_is_refused(
    embed: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`org/name` ya da tek parcali bir kimlik calisma dizininde varsa
    SentenceTransformer onu DIZIN olarak yukler; API bicimi denetler ama
    dosya sistemini goremez. Karar yuklemeyi yapan surecte verilir."""
    (tmp_path / "volumes" / "workspaces").mkdir(parents=True)
    (tmp_path / "yerel-dizin").mkdir()
    monkeypatch.chdir(tmp_path)
    for ref in ("volumes/workspaces", "yerel-dizin", "/etc", "~"):
        with pytest.raises(ValueError):
            embed.assert_hub_reference(ref, "hub")
    # Gercek bir hub kimligi (yerelde yok) ve katalog yolu gecer.
    embed.assert_hub_reference("intfloat/multilingual-e5-small", "hub")
    embed.assert_hub_reference(str(tmp_path / "yerel-dizin"), "catalog")


def test_model_version_reference_must_stay_inside_the_workspace(
    embed: ModuleType, tmp_path: Path
) -> None:
    """BUG-rag-8: ince ayarli versiyonun agirliklari calisma alanina indirilir
    ve betige GORELI dizin adi verilir. Yalnizca calisma alani icindeki
    mevcut dizin yuklenir; mutlak yol ya da `..` ile disari cikis reddedilir."""
    workspace = tmp_path / "ws"
    (workspace / "model").mkdir(parents=True)
    (tmp_path / "baska-proje").mkdir()

    resolved = embed.resolve_model_reference("model", "model-version", workspace=workspace)
    assert resolved == str((workspace / "model").resolve())

    for ref in ("../baska-proje", str(tmp_path / "baska-proje"), "yok"):
        with pytest.raises(ValueError):
            embed.resolve_model_reference(ref, "model-version", workspace=workspace)
    # Hub kaynagi eski kurala tabi: referans oldugu gibi doner.
    assert (
        embed.resolve_model_reference("intfloat/multilingual-e5-small", "hub", workspace=workspace)
        == "intfloat/multilingual-e5-small"
    )


def test_fine_tuned_e5_keeps_its_prefix_policy(embed: ModuleType) -> None:
    """Indirilen dizinin adi ('model') model ailesini soylemez; politika taban
    modelin adindan cikarilir. e5 tabanli ince ayar yine 'e5' onekini alir."""
    assert embed.resolve_prefix_policy("model") == "none"
    assert embed.resolve_prefix_policy("intfloat/multilingual-e5-small") == "e5"
