"""Quantization katalogu testleri.

Katalog IKIYE ayrilir ve bu ayrim kasitlidir:
  - egitim quantization'i: modelin agirliklari bu bicimde YUKLENIR,
  - export quantization'i: egitim bittikten SONRA uretilen artifact.
Ikisini tek listeye indirmek, kullaniciya "Q4_K_M ile egitebilirim"
gibi yanlis bir secenek sunardi; GGUF ile egitim yapilamaz.
"""

from __future__ import annotations

import pytest
from app.services.hardware import ComputeBackend
from app.services.quantization import (
    EXPORT_QUANTIZATIONS,
    TRAINING_ALIASES,
    TRAINING_QUANTIZATIONS,
    QuantizationFamily,
    export_quantizations_for_target,
    get_export_quantization,
    get_training_quantization,
    training_quantizations_for,
)


def test_catalog_keys_are_unique() -> None:
    training_keys = [spec.key for spec in TRAINING_QUANTIZATIONS]
    export_keys = [spec.key for spec in EXPORT_QUANTIZATIONS]
    assert len(training_keys) == len(set(training_keys))
    assert len(export_keys) == len(set(export_keys))


def test_gguf_is_export_only() -> None:
    """GGUF llama.cpp cikarim bicimidir; egitilemez."""
    gguf = [s for s in EXPORT_QUANTIZATIONS if s.family == QuantizationFamily.GGUF]
    assert len(gguf) >= 20
    training_keys = {spec.key for spec in TRAINING_QUANTIZATIONS}
    assert not training_keys & {spec.key for spec in gguf}


def test_bitsandbytes_formats_are_cuda_only() -> None:
    for key in ("4bit-nf4", "4bit-fp4", "8bit"):
        spec = get_training_quantization(key)
        assert spec is not None
        assert set(spec.backends) == {ComputeBackend.CUDA}


def test_apple_silicon_training_options_are_unquantized() -> None:
    """MPS'te bitsandbytes yok; geriye yalnizca tam hassasiyet kalir."""
    options = training_quantizations_for(ComputeBackend.MPS)
    assert options, "MPS icin en az bir egitim secenegi olmalidir"
    assert {spec.key for spec in options} <= {"none-bf16", "none-fp16", "none-fp32"}


def test_cuda_offers_every_family() -> None:
    options = training_quantizations_for(ComputeBackend.CUDA)
    assert len(options) == len(TRAINING_QUANTIZATIONS)


def test_legacy_none_alias_resolves() -> None:
    """Eski config'lerde quantization='none' yazar; bf16'ya esler."""
    assert TRAINING_ALIASES["none"] == "none-bf16"
    assert get_training_quantization("none") is not None
    assert get_training_quantization("none").key == "none-bf16"  # type: ignore[union-attr]


def test_unknown_keys_return_none() -> None:
    assert get_training_quantization("q4_k_m") is None
    assert get_export_quantization("4bit-magic") is None


@pytest.mark.parametrize("spec", EXPORT_QUANTIZATIONS)
def test_export_bytes_per_param_is_plausible(spec) -> None:  # type: ignore[no-untyped-def]
    """fp32'den agir ya da 1 bit'ten hafif bir bicim yoktur."""
    assert 0.1 <= spec.bytes_per_param <= 4.0


@pytest.mark.parametrize("spec", TRAINING_QUANTIZATIONS)
def test_training_specs_declare_backends(spec) -> None:  # type: ignore[no-untyped-def]
    assert spec.backends, f"{spec.key} hicbir arka uc bildirmemiş"
    assert spec.description


def test_quantization_ladder_is_monotonic() -> None:
    """Q2 < Q3 < Q4 < Q5 < Q6 < Q8: daha yuksek bit, daha buyuk dosya."""
    ladder = ["Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
    sizes = []
    for key in ladder:
        spec = get_export_quantization(key)
        assert spec is not None, f"{key} katalogda yok"
        sizes.append(spec.bytes_per_param)
    assert sizes == sorted(sizes), f"Siralama bozuk: {list(zip(ladder, sizes, strict=True))}"


def test_gguf_target_lists_only_gguf() -> None:
    options = export_quantizations_for_target("gguf")
    assert options
    assert all(spec.family == QuantizationFamily.GGUF for spec in options)


def test_pre_quantized_formats_require_a_matching_base() -> None:
    """GPTQ/AWQ ile egitim, ancak onceden quantize edilmis temel modelle."""
    for key in ("gptq-4bit", "awq-4bit"):
        spec = get_training_quantization(key)
        assert spec is not None
        assert spec.requires_prequantized is True

    assert get_training_quantization("4bit-nf4").requires_prequantized is False  # type: ignore[union-attr]
