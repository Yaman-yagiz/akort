"""Donanim profili ve arka uc yetenek testleri.

Bu testlerin varlik sebebi: yetenek tablosu YANLIS olursa hesaplayici
kullaniciya calismayacak bir konfigurasyon onerir. En tehlikeli hata
Apple Silicon'da 4-bit QLoRA'yi mumkun gostermektir; bitsandbytes CUDA
cekirdeklerine baglidir ve MPS'te calismaz.
"""

from __future__ import annotations

import pytest
from app.services.hardware import (
    CAPABILITIES,
    PROFILE_INDEX,
    PROFILES,
    ComputeBackend,
    HardwareClass,
    custom_profile,
    fallback_profile,
    get_profile,
)


def test_no_profile_is_privileged_as_the_target_machine() -> None:
    """Platformun sabit bir hedef karti YOKTUR.

    Eskiden RTX 4060 `is_reference=True` ile ayricalikliydi ve baska bir
    makinede calisan kullanici kendi kapasitesini degil bir baskasinin
    kapasitesini goruyordu. Donanim artik olculur; hicbir urun
    varsayilan degildir.
    """
    privileged = [p for p in PROFILES if p.is_fallback]
    assert len(privileged) == 1, "yedek profil tek olmali"
    assert privileged[0].key == "fallback-8gb"
    # Hicbir GERCEK urun yedek olarak isaretlenmemis olmali.
    assert not any(p.is_fallback and p.vendor for p in PROFILES)


def test_the_fallback_says_it_is_an_assumption() -> None:
    """Varsayim, olcummus gibi sunulmaz."""
    profile = fallback_profile()
    assert profile.is_fallback
    assert profile.backend == ComputeBackend.CUDA
    assert profile.accelerator_memory_mb == 8192
    joined = " ".join(note.text for note in profile.notes).lower()
    assert "varsayim" in joined
    assert "olculemedi" in joined


def test_profile_keys_are_unique() -> None:
    keys = [profile.key for profile in PROFILES]
    assert len(keys) == len(set(keys))
    assert len(PROFILE_INDEX) == len(PROFILES)


def test_unknown_profile_returns_none() -> None:
    assert get_profile("rtx-9999") is None


@pytest.mark.parametrize("profile", [p for p in PROFILES if p.backend == ComputeBackend.MPS])
def test_apple_profiles_cannot_use_bitsandbytes(profile) -> None:  # type: ignore[no-untyped-def]
    """bitsandbytes CUDA'ya baglidir; MPS'te 4-bit/8-bit QLoRA yoktur."""
    capabilities = profile.capabilities
    assert capabilities.bitsandbytes is False
    assert capabilities.paged_optimizers is False
    assert capabilities.mlx is True
    assert capabilities.container_gpu_passthrough is False


@pytest.mark.parametrize("profile", [p for p in PROFILES if p.backend == ComputeBackend.CUDA])
def test_cuda_profiles_support_the_contract_stack(profile) -> None:  # type: ignore[no-untyped-def]
    capabilities = profile.capabilities
    assert capabilities.bitsandbytes is True
    assert capabilities.paged_optimizers is True
    assert capabilities.container_gpu_passthrough is True
    assert capabilities.mlx is False


def test_cpu_backend_has_no_accelerator_features() -> None:
    capabilities = CAPABILITIES[ComputeBackend.CPU]
    assert capabilities.bitsandbytes is False
    assert capabilities.flash_attention is False
    assert capabilities.vllm is False
    assert capabilities.llama_cpp is True  # CPU cikarim hala mumkun


def test_unified_memory_leaves_room_for_the_operating_system() -> None:
    """Apple'da bellek GPU ile paylasilir; tamami modele verilemez."""
    apple = PROFILE_INDEX["apple-m4-pro-48gb"]
    discrete = PROFILE_INDEX["rtx-4090-24gb"]
    assert apple.unified_memory is True
    assert apple.usable_memory_fraction < discrete.usable_memory_fraction
    assert apple.usable_memory_mb < apple.accelerator_memory_mb


def test_unknown_bandwidth_is_not_fabricated() -> None:
    """Olculmemis degerler uydurulmaz; None kalir (Bolum 0.2)."""
    m5 = [p for p in PROFILES if p.key.startswith("apple-m5")]
    assert m5, "M5 profilleri kayitli olmalidir"
    assert all(profile.memory_bandwidth_gbps is None for profile in m5)
    assert all(
        "olculmemis" in " ".join(note.text for note in profile.notes).lower() for profile in m5
    ), "Bant genisligi bilinmiyorsa profil bunun nedenini tasimalidir."


def test_custom_profile_round_trips() -> None:
    profile = custom_profile(
        name="Kendi makinem",
        backend=ComputeBackend.CUDA,
        accelerator_memory_mb=20_480,
        system_ram_mb=65_536,
        cpu_cores=24,
        memory_bandwidth_gbps=640.0,
        compute_capability="8.6",
    )
    assert profile.key == "custom"
    assert profile.hardware_class == HardwareClass.DISCRETE_GPU
    assert profile.capabilities.bitsandbytes is True
    assert profile.usable_memory_mb == int(20_480 * profile.usable_memory_fraction)


def test_custom_unified_profile_uses_unified_fraction() -> None:
    profile = custom_profile(
        name="Bilinmeyen Mac",
        backend=ComputeBackend.MPS,
        accelerator_memory_mb=32_768,
        system_ram_mb=32_768,
        cpu_cores=12,
        unified_memory=True,
    )
    assert profile.usable_memory_mb < 32_768 * 0.9
    assert profile.capabilities.bitsandbytes is False
