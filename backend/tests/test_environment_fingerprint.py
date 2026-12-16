"""Ortam parmak izi ve tekrarlanabilirlik hukmu.

Repro paketi zengindi ama bir SONUC cikarmiyordu. Bu testler hukmun
gercekten olgulara dayandigini ve dusuren olgunun adinin yazildigini
gosterir.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.compute import get_provider
from app.services.repro import (
    BEST_EFFORT,
    NOT_REPRODUCIBLE,
    REPRODUCIBLE,
    assess_reproducibility,
    reconcile_accelerator,
)

CLEAN_GIT = {"commit": "a" * 40, "dirty": False, "branch": "main"}
RESOLVED_IMAGE = {
    "ref": "akort/training-text-classification:1",
    "resolved": True,
    "image_id": "sha256:" + "b" * 64,
    "repo_digest": "akort/training-text-classification@sha256:" + "c" * 64,
    "revision": "f" * 40,
    "revision_dirty": False,
}
VERSIONS = {"torch": "2.14.0", "transformers": "4.60.0", "gpu_name": "NVIDIA GeForce RTX 4060"}
DATASET = {"content_hash": "d" * 64, "split_hash": "e" * 64}


def _assess(**overrides: Any) -> dict[str, Any]:
    versions = overrides.pop("versions", VERSIONS)
    accelerator = overrides.pop(
        "accelerator",
        reconcile_accelerator(declared="NVIDIA GeForce RTX 4060", versions=versions),
    )
    base: dict[str, Any] = {
        "git": CLEAN_GIT,
        "image": RESOLVED_IMAGE,
        "versions": versions,
        "dataset": DATASET,
        "deterministic": True,
        "is_mock": False,
        "accelerator": accelerator,
    }
    base.update(overrides)
    return assess_reproducibility(**base)


def test_a_clean_pinned_run_is_reproducible() -> None:
    assert _assess()["verdict"] == REPRODUCIBLE


def test_a_dirty_working_tree_makes_the_run_not_reproducible() -> None:
    """Bu canli olarak olculdu: `git.dirty: true` kaydediliyor ve
    hicbir yerde bir sey soylemiyordu.

    Kirli agacta commit tek basina kosan kodu geri getirmez; bu bir
    uyari degil, engeldir.
    """
    verdict = _assess(git={**CLEAN_GIT, "dirty": True})
    assert verdict["verdict"] == NOT_REPRODUCIBLE
    assert any("kirli" in blocker.lower() for blocker in verdict["blockers"])


def test_a_mutable_tag_alone_is_only_best_effort() -> None:
    """Etiket degismez kimlik degildir.

    `akort/training-text-classification:1` iki kosuda iki farkli imaji
    gosterebilir. Kosu kurulabilir ama ayni ortam GARANTI edilemez.
    """
    verdict = _assess(image={"ref": "akort/x:1", "resolved": False, "reason": "imaj bulunamadi"})
    assert verdict["verdict"] == BEST_EFFORT
    assert any("etiket" in caveat.lower() for caveat in verdict["caveats"])


def test_a_mock_run_never_claims_reproducibility() -> None:
    """Mock kosu gercek egitim degildir; damgasi da olmamali."""
    verdict = _assess(is_mock=True)
    assert verdict["verdict"] == NOT_REPRODUCIBLE


def test_nondeterministic_mode_is_a_caveat_not_a_blocker() -> None:
    """Iki sey ayni degildir.

    "Tekrarlanamaz" ile "birebir ayni sayilari vermeyebilir" tek bir
    bayrakla gosterilseydi kullanici ya gereksiz endiselenir ya da
    yanlis guvende olurdu.
    """
    verdict = _assess(deterministic=False)
    assert verdict["verdict"] == BEST_EFFORT
    assert verdict["blockers"] == []


def test_the_verdict_always_names_the_fact_that_lowered_it() -> None:
    """Gerekcesiz hukum, hukum degildir."""
    for overrides in (
        {"git": {**CLEAN_GIT, "dirty": True}},
        {"deterministic": False},
        {"dataset": {"content_hash": None, "split_hash": None}},
        {"versions": {}},
    ):
        verdict = _assess(**overrides)
        assert verdict["verdict"] != REPRODUCIBLE
        assert verdict["blockers"] or verdict["caveats"], overrides


def test_the_measured_accelerator_wins_over_the_declared_one() -> None:
    """Iki alan ayni anda GPU iddia ediyordu ve uyusmuyorlardi.

    Canli olcum: `host.gpu_model` bostu (ayar), `library_versions.gpu_name`
    "Apple Metal" idi (konteyner icinde olculdu). Hangisinin gecerli
    oldugu hicbir yerde yazili degildi.
    """
    block = reconcile_accelerator(declared="", versions={"gpu_name": "Apple Metal"})
    assert block["effective"] == "Apple Metal"
    assert block["agreement"] == "measured_only"

    mismatch = reconcile_accelerator(
        declared="NVIDIA GeForce RTX 4060", versions={"gpu_name": "Apple Metal"}
    )
    assert mismatch["agreement"] == "mismatch"
    assert mismatch["effective"] == "Apple Metal"
    # Beyan SILINMEZ: ikisinin ayrilmasi da bir bilgidir.
    assert mismatch["declared"] == "NVIDIA GeForce RTX 4060"


def test_a_mismatch_lowers_the_verdict_but_does_not_block_it() -> None:
    accelerator = reconcile_accelerator(
        declared="NVIDIA GeForce RTX 4060", versions={"gpu_name": "Apple Metal"}
    )
    verdict = _assess(accelerator=accelerator)
    assert verdict["verdict"] == BEST_EFFORT
    assert any("donanim" in caveat.lower() for caveat in verdict["caveats"])


@pytest.mark.parametrize("kind", ["mock", "local-process"])
@pytest.mark.asyncio
async def test_providers_that_cannot_resolve_an_image_say_so(kind: str) -> None:
    """Uydurma bir digest, mock bir kosuya tekrarlanabilir damgasi verirdi.

    Her saglayici bu sorguyu YANITLAR; yanitlayamayan `resolved: False`
    ve bir gerekce doner.
    """
    result = await get_provider(kind).image_fingerprint("akort/training-x:1")
    assert result["resolved"] is False
    assert result["reason"]
    assert result["ref"] == "akort/training-x:1"


def test_every_provider_implements_the_fingerprint_contract() -> None:
    """Soyut yontem eklendiginde bir saglayici atlanmis olmasin.

    Bu depoda tekrar eden hata sinifi tam olarak budur: bir kod yolunda
    olan korumanin kardesinde olmamasi.
    """
    from app.compute.base import ComputeProvider

    for kind in ("mock", "local-process", "local-docker"):
        provider = get_provider(kind)
        assert type(provider).image_fingerprint is not ComputeProvider.image_fingerprint, kind
