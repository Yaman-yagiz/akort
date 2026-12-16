"""Hugging Face Hub'a yayinlama kapilari.

Yayinlama tek yonlu bir kapidir: depo silinse bile agirliklar indirilmis,
onbelleklenmis ve indekslenmis olabilir. Bu yuzden diger export
hedeflerinden daha sert kurallari vardir ve bu testler o kurallari sabitler.
"""

from __future__ import annotations

import pytest
from app.services.hub_publish import (
    PUBLISH_SOURCES,
    evaluate_readiness,
    resolve_config,
    validate_repo_id,
)

READY = {
    "is_mock": False,
    "status": "validated",
    "base_license": "apache-2.0",
    "has_checkpoint": True,
    "token_configured": True,
    "completed_export_targets": set(),
    "dossier_gaps": [],
}


def codes(readiness) -> set[str]:  # type: ignore[no-untyped-def]
    return {blocker.code for blocker in readiness.blockers}


# --- Depo kimligi ----------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["yaman/soc-asistani", "Org-Adi/model.v2", "a/b", "kullanici/model_adi-1.0"],
)
def test_valid_repo_ids(value: str) -> None:
    assert validate_repo_id(value) == value


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "sadece-depo",
        "cok/fazla/bolum",
        "yaman/-tire-ile-baslar",
        "yaman/bosluk iceren",
        "-kotu/model",
        "yaman/",
        "/model",
        "yaman/model?query=1",
    ],
)
def test_invalid_repo_ids_are_refused(value: str) -> None:
    with pytest.raises(ValueError):
        validate_repo_id(value)


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("  ", "hub_repo_id_empty"),
        ("sadece-depo", "hub_repo_id_format"),
        ("cok/fazla/bolum", "hub_repo_id_slashes"),
        ("yaman/bosluk iceren", "hub_repo_id_chars"),
    ],
)
def test_repo_id_errors_carry_a_stable_code(value: str, code: str) -> None:
    """Arayuz nedeni koddan kendi dilinde yazar (eskiden tek genel mesaj)."""
    from app.services.hub_publish import PublishConfigError

    with pytest.raises(PublishConfigError) as caught:
        validate_repo_id(value)
    assert caught.value.code == code


def test_repo_id_is_trimmed() -> None:
    assert validate_repo_id("  yaman/model  ") == "yaman/model"


# --- Hazirlik kapisi -------------------------------------------------------


def test_ready_version_can_publish() -> None:
    readiness = evaluate_readiness(**READY)  # type: ignore[arg-type]
    assert readiness.can_publish
    assert not [b for b in readiness.blockers if b.severity == "error"]


def test_mock_version_cannot_be_published() -> None:
    """Mock agirliklar gercek degil; yayinlamak yanlis bilgi dagitmaktir."""
    readiness = evaluate_readiness(**{**READY, "is_mock": True})  # type: ignore[arg-type]
    assert not readiness.can_publish
    assert "mock_version_not_allowed" in codes(readiness)


def test_missing_token_blocks_publishing() -> None:
    # P8: yayin AYRI yazma token'i ister; indirme token'i yetmez.
    readiness = evaluate_readiness(**{**READY, "token_configured": False})  # type: ignore[arg-type]
    assert not readiness.can_publish
    assert "hf_publish_token_missing" in codes(readiness)


def test_unknown_license_blocks_publishing() -> None:
    """Lisansi bilinmeyen agirliklari dagitmak hak ihlali olabilir."""
    readiness = evaluate_readiness(**{**READY, "base_license": None})  # type: ignore[arg-type]
    assert not readiness.can_publish
    assert "base_license_unknown" in codes(readiness)


def test_missing_checkpoint_blocks_publishing() -> None:
    readiness = evaluate_readiness(**{**READY, "has_checkpoint": False})  # type: ignore[arg-type]
    assert not readiness.can_publish
    assert "no_source_checkpoint" in codes(readiness)


def test_draft_status_warns_but_does_not_block() -> None:
    """Taslak bir versiyonu OZEL bir depoya yuklemek mesru bir kullanim."""
    readiness = evaluate_readiness(**{**READY, "status": "draft"})  # type: ignore[arg-type]
    assert readiness.can_publish
    warning = next(b for b in readiness.blockers if b.code == "version_not_validated")
    assert warning.severity == "warning"


def test_an_incomplete_dossier_blocks_publishing_without_an_override() -> None:
    """Yayin geri alinamaz; kanit kapisi burada gecilemez.

    Eskiden `validated` bir versiyon terfi kapisindan hic gecmeden
    yayinlanabiliyordu. Kanit kapisi terfide vardi, kardes yolda yoktu.
    """
    readiness = evaluate_readiness(**{**READY, "dossier_gaps": ["1b", "2c"]})  # type: ignore[arg-type]
    assert not readiness.can_publish
    assert "dossier_incomplete" in codes(readiness)
    blocker = next(b for b in readiness.blockers if b.code == "dossier_incomplete")
    assert blocker.severity == "error"
    assert blocker.detail["missing_items"] == ["1b", "2c"]


def test_available_sources_follow_completed_exports() -> None:
    plain = evaluate_readiness(**READY)  # type: ignore[arg-type]
    assert plain.available_sources == ["adapter"]

    rich = evaluate_readiness(
        **{**READY, "completed_export_targets": {"merged-safetensors", "gguf"}}  # type: ignore[arg-type]
    )
    assert set(rich.available_sources) == {"adapter", "merged", "gguf"}


# --- Konfigurasyon ---------------------------------------------------------


def test_repository_is_private_by_default() -> None:
    """Yanlislikla herkese acik yayinlamak geri alinamayan tek hatadir."""
    resolved = resolve_config({"repo_id": "yaman/model"}, available_sources=["adapter"])
    assert resolved["private"] is True
    assert resolved["source"] == "adapter"
    assert resolved["include_model_card"] is True


def test_public_requires_an_explicit_choice() -> None:
    resolved = resolve_config(
        {"repo_id": "yaman/model", "private": False}, available_sources=["adapter"]
    )
    assert resolved["private"] is False


def test_unavailable_source_is_refused() -> None:
    with pytest.raises(ValueError, match="hazir degil"):
        resolve_config({"repo_id": "yaman/model", "source": "gguf"}, available_sources=["adapter"])


def test_unknown_source_is_refused() -> None:
    with pytest.raises(ValueError):
        resolve_config(
            {"repo_id": "yaman/model", "source": "sihirli"}, available_sources=["adapter"]
        )


def test_commit_message_is_bounded() -> None:
    resolved = resolve_config(
        {"repo_id": "yaman/model", "commit_message": "x" * 500}, available_sources=["adapter"]
    )
    assert len(resolved["commit_message"]) == 200


def test_empty_commit_message_gets_a_default() -> None:
    resolved = resolve_config(
        {"repo_id": "yaman/model", "commit_message": "   "}, available_sources=["adapter"]
    )
    assert resolved["commit_message"] == "Upload from Akort"


def test_model_card_cannot_be_disabled() -> None:
    """Lisans ve kisitlar agirliklarla birlikte gitmeli."""
    resolved = resolve_config(
        {"repo_id": "yaman/model", "include_model_card": False}, available_sources=["adapter"]
    )
    assert resolved["include_model_card"] is True


def test_every_declared_source_is_reachable() -> None:
    for source in PUBLISH_SOURCES:
        resolved = resolve_config(
            {"repo_id": "yaman/model", "source": source},
            available_sources=list(PUBLISH_SOURCES),
        )
        assert resolved["source"] == source


# --- Yukleme oncesi hazirlik -------------------------------------------------


def test_publish_staging_includes_and_excludes_the_right_files(
    tmp_path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Depoya NE gidecegi, gitmeyecegi kadar onemli.

    Optimizer durumu ve `trainer_state.json` platform ici dosyalardir:
    yuzlerce MB tutarlar ve baskasinin isine yaramaz. Model card ve lisans
    ise agirliklarla birlikte GITMEK ZORUNDA.

    Ag cagrisi yapilmaz; yalnizca yukleme oncesi hazirlik calistirilir.
    """
    import importlib.util
    import sys
    from pathlib import Path

    training_root = Path(__file__).resolve().parent.parent.parent / "training"
    monkeypatch.setenv("WORKSPACE", str(tmp_path))
    monkeypatch.syspath_prepend(str(training_root))
    # `common.reporter` WORKSPACE'i IMPORT aninda okur. Baska bir test onu once
    # yukladiysa (test_inference serve.py'yi WORKSPACE'siz yukler) onbellekteki
    # modul /workspace'i gosterir ve test siraya bagli duserdi. Modul temiz
    # yuklenir; test bitince onceki onbellek aynen geri konur.
    for name in [n for n in sys.modules if n.split(".")[0] == "common"]:
        monkeypatch.delitem(sys.modules, name)

    def _drop_fresh_common() -> None:
        for name in [n for n in sys.modules if n.split(".")[0] == "common"]:
            del sys.modules[name]

    request.addfinalizer(_drop_fresh_common)

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_config.json").write_text('{"peft_type":"LORA"}')
    (checkpoint / "adapter_model.safetensors").write_bytes(b"\x00" * 128)
    (checkpoint / "tokenizer.json").write_text("{}")
    for skipped in ("optimizer.pt", "trainer_state.json", "_manifest.json", "scheduler.pt"):
        (checkpoint / skipped).write_bytes(b"\x00" * 64)

    spec = importlib.util.spec_from_file_location(
        "hf_hub_export_under_test", training_root / "export" / "hf_hub_export.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["hf_hub_export_under_test"] = module
    spec.loader.exec_module(module)

    module.fetch_checkpoint = lambda _spec, _destination: checkpoint  # type: ignore[attr-defined]

    payload = {
        "config": {"source": "adapter", "repo_id": "kullanici/model"},
        "base_model": {
            "hf_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "license": "Apache-2.0",
            "license_url": "https://example.invalid/license",
        },
        "checkpoint": {"s3_prefix": "x"},
        "model_card": "---\nlicense: apache-2.0\n---\n\n# Model\n",
        "output_prefix": "exports/test",
    }

    staging = module._staging_from_source(payload)
    module._write_model_card(staging, payload)
    names = {item["name"] for item in module._describe(staging)}

    assert "adapter_config.json" in names
    assert "adapter_model.safetensors" in names
    assert "README.md" in names, "model card yuklenmeli"
    assert any("LICENSE" in name for name in names), "lisans yuklenmeli"

    for skipped in ("optimizer.pt", "trainer_state.json", "_manifest.json", "scheduler.pt"):
        assert skipped not in names, f"{skipped} yuklenmemeli"


def test_publish_refuses_without_a_model_card(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lisans ve kisitlar agirliklarla birlikte gitmeli; kartsiz yayin yok."""
    import importlib.util
    import sys
    from pathlib import Path

    training_root = Path(__file__).resolve().parent.parent.parent / "training"
    monkeypatch.setenv("WORKSPACE", str(tmp_path))
    monkeypatch.syspath_prepend(str(training_root))

    spec = importlib.util.spec_from_file_location(
        "hf_hub_export_no_card", training_root / "export" / "hf_hub_export.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["hf_hub_export_no_card"] = module
    spec.loader.exec_module(module)

    with pytest.raises(RuntimeError, match="Model card"):
        module._write_model_card(tmp_path, {"model_card": ""})
