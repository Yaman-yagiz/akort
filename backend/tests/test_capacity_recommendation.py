"""Onerilen konfigurasyonun hangi odunu verdigi.

Gercek sikayet, DGX Spark profili eklenince ortaya cikti: 96 GB
kullanilabilir bellegi olan bir makinede 4-bit quantization oneriliyor ve
bellegin %7.9'u kullaniliyordu. Quantization bedava degildir - kalite
kaybi getirir - ve orada gerek yoktu.

Neden: arama dongusunde quantization DISTAYDI ve listenin basinda
`4bit-nf4` vardi, yani siğan ilk secenek her zaman 4-bit oluyordu. 8 GB'lik
referans makinede fark edilmiyordu cunku orada zaten baska secenek yok.
"""

from __future__ import annotations

import pytest
from app.services.capacity import (
    SEARCH_SEQ_LENGTHS,
    ModelShape,
    find_feasible_training_config,
)
from app.services.hardware import get_profile

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

MISTRAL_7B = ModelShape(7_250_000_000, 4096, 32, 32768, 32, 8, 32768)
QWEN_05B = ModelShape(494_000_000, 896, 24, 151936, 14, 2, 32768)
QWEN_15B = ModelShape(1_540_000_000, 1536, 28, 151936, 12, 2, 32768)
QWEN_3B = ModelShape(3_090_000_000, 2048, 36, 151936, 16, 2, 32768)


def _recommend(profile_key: str, shape: ModelShape) -> dict:
    config = find_feasible_training_config(
        profile=get_profile(profile_key),
        shape=shape,
        target_modules=TARGET_MODULES,
    )
    assert config is not None, f"{profile_key}: konfigurasyon bulunamadi"
    return config


def _fits_at(profile_key: str, shape: ModelShape, seq_len: int) -> bool:
    """Bu baglamda herhangi bir quantization/batch ile RAHAT (yesil) sigar mi.

    Onerici once yesil bolgeyi arar; sinirdaki (sari) secenek yalnizca yesil
    yoksa ve `tight` isaretiyle doner.
    """
    config = find_feasible_training_config(
        profile=get_profile(profile_key),
        shape=shape,
        target_modules=TARGET_MODULES,
        min_seq_length=seq_len,
    )
    return config is not None and config["max_seq_length"] >= seq_len and config["zone"] == "green"


@pytest.mark.parametrize("profile_key", ["dgx-spark-gb10-128gb", "h100-80gb", "rtx-4090-24gb"])
def test_large_memory_does_not_quantize_needlessly(profile_key: str) -> None:
    """Yer varken kalite feda edilmez."""
    config = _recommend(profile_key, MISTRAL_7B)
    assert config["quantization"] == "none-bf16", config


def test_small_card_still_quantizes_when_it_must() -> None:
    """Duzeltme, 8 GB'lik referans makineyi BOZMAMALI.

    7B model 7.7 GB'a bf16 sigmaz; orada 4-bit dogru cevaptir. Baglam, sigan
    EN UZUN adaydir: bir ustu tahmine gore sigmaz. (Eskiden burada 2048
    bekleniyordu; katalogun RTX 4060 olcumu 4-bit 7B icin 512 tokende 7600 MB
    gosterir, 2048 bu kartta gercekci degildir.)
    """
    config = _recommend("rtx-4060-8gb", MISTRAL_7B)
    assert config["quantization"] == "4bit-nf4", config
    longer = [s for s in SEARCH_SEQ_LENGTHS if s > config["max_seq_length"]]
    if longer:
        assert _fits_at("rtx-4060-8gb", MISTRAL_7B, min(longer)) is False, config


def test_small_card_uses_bf16_for_a_small_model() -> None:
    """8 GB'ta bile, siğiyorsa quantization'a gerek yok."""
    config = _recommend("rtx-4060-8gb", QWEN_05B)
    assert config["quantization"] == "none-bf16", config


def test_context_is_preferred_over_quantization_quality() -> None:
    """Baglam DISTA aranir: kisa baglam gorevi bozar, quantization yalnizca
    kaliteyi bir miktar dusurur.

    3B (152 bin sozluk) 8 GB'ta bf16 ancak cok kisa baglamda sigar; dogru
    cevap 4-bit/8-bit ile 2048'dir. 4096 bu kartta sigmaz.
    """
    config = _recommend("rtx-4060-8gb", QWEN_3B)
    assert config["max_seq_length"] == 2048, config
    assert config["quantization"] in {"8bit", "4bit-nf4"}, config
    assert _fits_at("rtx-4060-8gb", QWEN_3B, 4096) is False


def test_a_small_llm_needs_no_quantization_with_the_chunked_loss() -> None:
    """Parcali kayipla (training/common/chunked_loss.py) logit tensoru tek parca
    kadardir: 1.5B 8 GB'ta bf16 ile 2048 token, batch 2 sigar.

    Olculdu (2026-10-13, RTX 4060, tam uzunlukta 2048 x 2 SFT): isin payi
    4.848 MB, tahmin 5.779 MB. Eski kayipta (tam logit, fp32) ayni ayarin
    logit'i tek basina 7,5 GB'ti; oneri 1024'te 8-bit'e dusuyordu.
    """
    config = _recommend("rtx-4060-8gb", QWEN_15B)
    assert config["quantization"] == "none-bf16", config
    assert config["max_seq_length"] == 2048, config


def test_recommendation_fits_the_budget() -> None:
    """Onerilen konfigurasyon gercekten siğmali."""
    for profile_key in ("rtx-4060-8gb", "dgx-spark-gb10-128gb"):
        profile = get_profile(profile_key)
        config = _recommend(profile_key, MISTRAL_7B)
        assert (
            config["estimated_vram_mb"] <= profile.usable_memory_mb
        ), f"{profile_key}: {config['estimated_vram_mb']} > {profile.usable_memory_mb}"


def test_gb10_profile_is_unified_memory_on_cuda() -> None:
    """GB10 yeni bir birlesim: CUDA arka ucu + birlesik bellek.

    Simdiye kadar birlesik bellek yalnizca Apple (MPS) tarafindaydi.
    """
    profile = get_profile("dgx-spark-gb10-128gb")
    assert profile.backend == "cuda"
    assert profile.unified_memory is True
    assert profile.usable_memory_mb < profile.accelerator_memory_mb
    # Olculmemis varsayimlar ve arm64 kisiti NOT olarak tasinmali.
    assert any("aarch64" in note.text for note in profile.notes)
