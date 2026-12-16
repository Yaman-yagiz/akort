"""Degerlendirme yolunda bitsandbytes kapisi.

Gercek sikayet: `evaluation_runs` tablosu BOSTU. Bir degerlendirme
baslatilinca 5 saniyede dusuyor, kullanici yalnizca "Degerlendirme
basarisiz oldu" goruyordu. Iki ayri kusur vardi:

  1. `evaluate.py` quantization icin kendi varsayilanina (`4bit-nf4`)
     dusuyordu; bitsandbytes olmayan bir dugumde her kosu duserdi.
     Egitim on-ucusu bu kontrolu YAPIYORDU, degerlendirme yolunda HIC YOKTU.
  2. Konteynerin ciktisi toplaniyor ama hicbir yere yazilmiyordu; calisma
     alani da siliniyordu. Hata teshis edilemiyordu.

Kontrol artik tek yerde (`app.services.nodes`) ve her iki yol da oradan
gecer.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.services import nodes
from app.services.evaluation import SERVED_QUANTIZATION, resolve_precision


def resolve_quantization(config: dict[str, Any], node: Any) -> str:
    """LLM setinin etkin quantization'i (boyutu bilinmeyen model)."""
    return str(resolve_precision(config, node, task_type="llm-sft")["quantization"])


class StubNode:
    def __init__(self, backend: str) -> None:
        self.backend = backend


CUDA = StubNode("cuda")
MPS = StubNode("mps")


# --- Dugum yetenegi ----------------------------------------------------


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_bitsandbytes_backends_are_supported(backend: str) -> None:
    assert nodes.supports_bitsandbytes(StubNode(backend)) is True


@pytest.mark.parametrize("backend", ["mps", "cpu", "", "metal"])
def test_other_backends_are_not_supported(backend: str) -> None:
    assert nodes.supports_bitsandbytes(StubNode(backend)) is False


def test_unknown_node_is_not_blocked() -> None:
    """Dugum bilinmiyorsa tahminle is reddedilmez."""
    assert nodes.supports_bitsandbytes(None) is True


# --- Varsayilanin cozulmesi --------------------------------------------


def test_default_is_the_served_precision_on_cuda() -> None:
    """Varsayilan sunulan hassasiyettir (bf16); 4-bit yalnizca bellek yetmezse.

    Eskiden CUDA'da 4-bit'ti: QLoRA adaptoru 4-bit tabanda 1,000, sunulan
    bf16 tabanda 0,470 aldi (ayrinti `test_evaluation_precision.py`).
    """
    assert resolve_quantization({}, CUDA) == SERVED_QUANTIZATION


def test_default_never_needs_bitsandbytes_where_it_is_absent() -> None:
    """Varsayilan yuzunden kosu dusmemeli."""
    assert resolve_quantization({}, MPS) == SERVED_QUANTIZATION
    assert SERVED_QUANTIZATION not in nodes.BITSANDBYTES_QUANTIZATIONS


@pytest.mark.parametrize("backend_node", [CUDA, MPS, None], ids=["cuda", "mps", "bilinmiyor"])
def test_explicit_choice_is_never_silently_changed(backend_node: Any) -> None:
    """Kullanici acikca sectiyse baska bir sey OLCULMEZ.

    Varsayilani dugume gore cozmek guvenlidir; kullanicinin secimini
    degistirmek olcumu sessizce baskalastirirdi.
    """
    assert resolve_quantization({"quantization": "8bit"}, backend_node) == "8bit"


def test_resolved_value_is_always_written() -> None:
    """Betigin kendi varsayilanina dusmesine izin verilmez."""
    for node in (CUDA, MPS, None):
        assert resolve_quantization({}, node)


# --- Konfigurasyon taramasi --------------------------------------------


def test_quantization_field_is_detected() -> None:
    assert nodes.needs_bitsandbytes({"quantization": "4bit-nf4"}) == ["quantization"]


def test_paged_optimizer_is_detected() -> None:
    assert nodes.needs_bitsandbytes({"optim": "paged_adamw_8bit"}) == ["optim"]


def test_clean_config_needs_nothing() -> None:
    assert nodes.needs_bitsandbytes({"quantization": "none", "optim": "adamw_torch"}) == []


# --- Hata ciktisinin kaydedilmesi --------------------------------------


def test_failure_detail_keeps_the_log_tail() -> None:
    """Teshis edilemeyen hata, duzeltilemeyen hatadir."""
    from app.workers.evaluation_runner import _failure_detail

    detail = _failure_detail("Basarisiz oldu.", ["satir 1", "PackageNotFoundError: bitsandbytes"])

    assert "Basarisiz oldu." in detail
    assert "PackageNotFoundError: bitsandbytes" in detail


def test_failure_detail_is_bounded() -> None:
    """Uzun cikti error_message'i sisirmemeli."""
    from app.workers.evaluation_runner import FAILURE_LOG_CHARS, _failure_detail

    detail = _failure_detail("Basarisiz.", [f"satir {i}" * 40 for i in range(500)])

    assert len(detail) < FAILURE_LOG_CHARS + 500
    # Kuyruk saklanir: hata en sonda olur.
    assert "satir 499" in detail


def test_failure_detail_without_logs_is_unchanged() -> None:
    from app.workers.evaluation_runner import _failure_detail

    assert _failure_detail("Sadece mesaj.", None) == "Sadece mesaj."
    assert _failure_detail("Sadece mesaj.", []) == "Sadece mesaj."


def test_training_and_evaluation_share_one_source() -> None:
    """Ayni kontrolun iki kopyasi zamanla ayrisir; bu hata boyle dogdu."""
    from app.services import training_jobs

    assert training_jobs._needs_bitsandbytes is nodes.needs_bitsandbytes
    assert training_jobs.BITSANDBYTES_QUANTIZATIONS is nodes.BITSANDBYTES_QUANTIZATIONS
