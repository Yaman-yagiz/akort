"""Donanim kapasite hesaplayicisi testleri (Bolum 8 + istek 5).

Hesaplayicinin isi tek cumlede: "bu makinede bu model egitilebilir mi,
cikarim yapilabilir mi, hangi quantization ile?" Yanlis 'evet' demek,
kullaniciya saatler suren bir OOM hazirlamak demektir; bu yuzden testler
bilinen dogru sonuclari (Bolum 2.1 gerceklik tablosu) sabitler.
"""

from __future__ import annotations

from app.services.capacity import (
    check_quantization_support,
    evaluate_inference,
    evaluate_training,
    find_feasible_training_config,
    kv_cache_mb,
    summarize_quantization_options,
)
from app.services.hardware import PROFILE_INDEX, ComputeBackend, fallback_profile
from app.services.vram import ModelShape

ATTENTION_MLP = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Gercek mimari degerleri (config.json'larindan).
QWEN_1_5B = ModelShape(
    1_540_000_000, 1536, 28, 151936, 12, num_key_value_heads=2, context_length=32768
)
MISTRAL_7B = ModelShape(
    7_250_000_000, 4096, 32, 32768, 32, num_key_value_heads=8, context_length=32768
)
LLAMA_70B = ModelShape(
    70_600_000_000, 8192, 80, 128256, 64, num_key_value_heads=8, context_length=8192
)

RTX_4060 = PROFILE_INDEX["rtx-4060-8gb"]
M4_PRO_48 = PROFILE_INDEX["apple-m4-pro-48gb"]
M5_PRO_48 = PROFILE_INDEX["apple-m5-pro-48gb"]
CPU_16 = PROFILE_INDEX["cpu-16gb"]


def train(profile, shape, **kwargs):  # type: ignore[no-untyped-def]
    params = {
        "quantization": "4bit-nf4",
        "lora_r": 16,
        "target_modules": ATTENTION_MLP,
        "batch_size": 1,
        "seq_len": 1024,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
    }
    params.update(kwargs)
    return evaluate_training(profile=profile, shape=shape, **params)


# --- Egitim ----------------------------------------------------------------


def test_small_model_qlora_fits_the_reference_gpu() -> None:
    result = train(RTX_4060, QWEN_1_5B)
    assert result.feasible
    assert result.zone == "green"
    assert result.utilization < 1.0


def test_70b_does_not_fit_anywhere_in_this_platform() -> None:
    """Tek makine, 8-128 GB: 70B QLoRA egitimi mumkun degil."""
    for profile in (RTX_4060, M4_PRO_48, PROFILE_INDEX["apple-m4-max-128gb"]):
        result = train(profile, LLAMA_70B, quantization="none-bf16", optim="adamw_torch")
        assert not result.feasible, f"{profile.key} 70B bf16 egitimini kaldiramaz"
        assert result.zone == "red"


def test_apple_silicon_rejects_bitsandbytes_quantization() -> None:
    """En kritik kural: MPS'te 4-bit QLoRA YOK."""
    result = train(M4_PRO_48, MISTRAL_7B, quantization="4bit-nf4")
    codes = {blocker.code for blocker in result.blockers}
    assert "bitsandbytes_unavailable" in codes
    assert not result.feasible


def test_apple_silicon_rejects_paged_optimizers() -> None:
    result = train(M4_PRO_48, QWEN_1_5B, quantization="none-bf16", optim="paged_adamw_8bit")
    codes = {blocker.code for blocker in result.blockers}
    assert "paged_optimizer_unavailable" in codes


def test_apple_silicon_can_train_in_bf16_with_enough_memory() -> None:
    """48 GB birlesik bellekte 7B bf16 LoRA sigar."""
    result = train(M4_PRO_48, MISTRAL_7B, quantization="none-bf16", optim="adamw_torch")
    assert result.feasible
    assert not [b for b in result.blockers if b.severity == "error"]


def test_quantization_support_check_is_independent_of_size() -> None:
    """Destek kontrolu modelden degil, arka uctan gelir."""
    blockers = check_quantization_support(M4_PRO_48, "8bit")
    assert [b.code for b in blockers] == ["bitsandbytes_unavailable"]
    assert check_quantization_support(RTX_4060, "8bit") == []


def test_auto_config_finds_a_configuration_for_the_reference_gpu() -> None:
    config = find_feasible_training_config(
        profile=RTX_4060, shape=MISTRAL_7B, target_modules=ATTENTION_MLP
    )
    assert config is not None
    assert config["quantization"] in {"4bit-nf4", "4bit-fp4", "hqq-4bit"}
    assert config["max_seq_length"] >= 256
    assert config["per_device_batch_size"] >= 1
    assert config["zone"] in {"green", "yellow"}


def test_auto_config_on_apple_never_suggests_bitsandbytes() -> None:
    config = find_feasible_training_config(
        profile=M4_PRO_48, shape=QWEN_1_5B, target_modules=ATTENTION_MLP
    )
    assert config is not None
    assert config["quantization"].startswith("none-")
    assert config["optim"] == "adamw_torch"


def test_auto_config_returns_none_when_nothing_fits() -> None:
    assert (
        find_feasible_training_config(
            profile=PROFILE_INDEX["apple-m1-8gb"],
            shape=LLAMA_70B,
            target_modules=ATTENTION_MLP,
        )
        is None
    )


def test_quantization_summary_marks_unsupported_rows() -> None:
    rows = summarize_quantization_options(
        profile=M4_PRO_48,
        shape=QWEN_1_5B,
        lora_r=16,
        target_modules=ATTENTION_MLP,
        seq_len=1024,
        batch_size=1,
    )
    by_key = {row["key"]: row for row in rows}
    assert by_key["4bit-nf4"]["supported_on_hardware"] is False
    assert by_key["none-bf16"]["supported_on_hardware"] is True
    # Desteklenmeyen satir yine de listelenir; kullanici NEDEN oldugunu gorur.
    assert by_key["4bit-nf4"]["blockers"]


# --- KV cache --------------------------------------------------------------


def test_kv_cache_scales_linearly_with_context() -> None:
    small = kv_cache_mb(MISTRAL_7B, context_tokens=2048)
    large = kv_cache_mb(MISTRAL_7B, context_tokens=8192)
    assert abs(large / small - 4.0) < 0.01


def test_grouped_query_attention_shrinks_the_kv_cache() -> None:
    """Mistral 7B'de 32 dikkat kafasina karsilik 8 KV kafasi vardir."""
    gqa = kv_cache_mb(MISTRAL_7B, context_tokens=4096)
    mha = kv_cache_mb(
        ModelShape(7_250_000_000, 4096, 32, 32768, 32, num_key_value_heads=32),
        context_tokens=4096,
    )
    assert abs(mha / gqa - 4.0) < 0.01


def test_unknown_kv_heads_falls_back_to_multi_head() -> None:
    shape = ModelShape(7_250_000_000, 4096, 32, 32768, 32)
    assert kv_cache_mb(shape, context_tokens=1024) == kv_cache_mb(
        ModelShape(7_250_000_000, 4096, 32, 32768, 32, num_key_value_heads=32),
        context_tokens=1024,
    )


# --- Cikarim ---------------------------------------------------------------


def test_7b_q4_runs_on_the_reference_gpu() -> None:
    result = evaluate_inference(
        profile=RTX_4060, shape=MISTRAL_7B, quantization="Q4_K_M", context_tokens=4096
    )
    assert result.feasible
    assert result.max_context_tokens >= 4096


def test_7b_bf16_does_not_run_on_8gb() -> None:
    result = evaluate_inference(
        profile=RTX_4060, shape=MISTRAL_7B, quantization="none-bf16", context_tokens=4096
    )
    assert not result.feasible
    assert result.zone == "red"


def test_large_unified_memory_beats_a_small_discrete_gpu() -> None:
    """128 GB Mac 70B Q4'u calistirir; 8 GB RTX 4060 calistirmaz.

    48 GB yetmez: Q4_K_M agirliklari ~40 GB, kullanilabilir bellek ~37 GB.
    """
    mac_128 = evaluate_inference(
        profile=PROFILE_INDEX["apple-m4-max-128gb"],
        shape=LLAMA_70B,
        quantization="Q4_K_M",
        context_tokens=2048,
    )
    mac_48 = evaluate_inference(
        profile=M4_PRO_48, shape=LLAMA_70B, quantization="Q4_K_M", context_tokens=2048
    )
    gpu = evaluate_inference(
        profile=RTX_4060, shape=LLAMA_70B, quantization="Q4_K_M", context_tokens=2048
    )
    assert mac_128.feasible
    assert not mac_48.feasible
    assert not gpu.feasible


def test_throughput_estimate_requires_measured_bandwidth() -> None:
    """Bant genisligi bilinmiyorsa token/s UYDURULMAZ (Bolum 0.2)."""
    known = evaluate_inference(
        profile=M4_PRO_48, shape=QWEN_1_5B, quantization="Q4_K_M", context_tokens=2048
    )
    unknown = evaluate_inference(
        profile=M5_PRO_48, shape=QWEN_1_5B, quantization="Q4_K_M", context_tokens=2048
    )
    assert known.estimated_tokens_per_sec is not None
    assert unknown.estimated_tokens_per_sec is None
    assert "bandwidth_unknown" in {blocker.code for blocker in unknown.blockers}


def test_throughput_falls_as_the_model_grows() -> None:
    """Cozumleme bellek bant genisligine baglidir; agirlik buyudukce yavaslar."""
    small = evaluate_inference(
        profile=RTX_4060, shape=QWEN_1_5B, quantization="Q4_K_M", context_tokens=1024
    )
    large = evaluate_inference(
        profile=PROFILE_INDEX["rtx-4090-24gb"],
        shape=MISTRAL_7B,
        quantization="Q4_K_M",
        context_tokens=1024,
    )
    assert small.estimated_tokens_per_sec is not None
    assert large.estimated_tokens_per_sec is not None
    # Ayni kartta olsalardi buyuk model daha yavas olurdu; burada 4090'in
    # bant genisligi 4060'in ~3.7 kati, model ~4.7 kati buyuk.
    assert large.estimated_tokens_per_sec < small.estimated_tokens_per_sec


def test_cpu_only_profile_reports_no_accelerator_features() -> None:
    result = train(CPU_16, QWEN_1_5B, quantization="none-bf16", optim="adamw_torch")
    assert CPU_16.backend == ComputeBackend.CPU
    assert not CPU_16.capabilities.bitsandbytes
    assert result.usable_memory_mb <= CPU_16.accelerator_memory_mb


def test_an_8gb_budget_trains_7b_qlora_but_leaves_no_room() -> None:
    """Bolum 2.1: Mistral 7B QLoRA 8 GB'de calisir, ama bos yer birakmaz.

    Olcut belirli bir urun degil, 8 GB'lik BUTCEDIR; yedek profil o
    butceyi temsil eder.
    """
    short = train(fallback_profile(), MISTRAL_7B, seq_len=512)
    long = train(fallback_profile(), MISTRAL_7B, seq_len=4096)
    assert short.feasible
    assert short.estimate_mb < short.usable_memory_mb
    # Baglam uzadikca aktivasyon ve KV maliyeti artar.
    assert long.estimate_mb > short.estimate_mb
