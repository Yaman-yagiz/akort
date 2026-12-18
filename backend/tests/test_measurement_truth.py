"""Accuracy of the hardware and measurement values shown in the UI (2026-10-15 audit).

Found in the live audit (Arch RTX 4060, Spark GB10):
- The CPU model showed as "x86_64"/"aarch64" (the architecture name).
- The GPU list on the measured hardware tab was empty (the API container cannot see GPUs).
- The measured profile lost bandwidth and TDP (the card in the catalog was not recognised);
  missing memory was made up as 8192 MB, missing cores as 4.
- Every NVIDIA card in the catalog showed "32 GB RAM, 8 cores".
- DEFAULT_HARDWARE_PROFILE took precedence over the measurement (Spark: profile
  122,570 MiB, measured 124,542 MiB).
- On Spark the peak memory was labelled with the Mac "Metal/RSS" text.
- The model card never printed CO2 (the key is `grams_co2e`, the card read `grams`).
"""

from __future__ import annotations

import types
import uuid
from typing import Any

import pytest

ARM_GB10_CPUINFO = "".join(
    f"processor\t: {i}\nCPU implementer\t: 0x41\nCPU part\t: {'0xd85' if i < 10 else '0xd87'}\n\n"
    for i in range(20)
)
X86_CPUINFO = "processor\t: 0\nmodel name\t: 13th Gen Intel(R) Core(TM) i5-13400F\n"


def test_the_cpu_model_is_read_from_cpuinfo_on_x86_and_arm() -> None:
    from app.services.host_metrics import parse_cpu_model

    assert parse_cpu_model(X86_CPUINFO) == "13th Gen Intel(R) Core(TM) i5-13400F"
    assert parse_cpu_model(ARM_GB10_CPUINFO) == "10 x Cortex-A725 + 10 x Cortex-X925"
    unknown = "processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xfff\n"
    assert parse_cpu_model(unknown) == "1 x ARM 0xfff"
    assert parse_cpu_model("") is None


def test_a_measured_card_is_matched_to_its_catalog_entry() -> None:
    from app.services import hardware

    assert hardware.catalog_profile_for("NVIDIA GeForce RTX 4060", 8188).key == "rtx-4060-8gb"
    assert hardware.catalog_profile_for("NVIDIA GB10", 124_542).key == "dgx-spark-gb10-128gb"
    # Even if the name matches, a very different memory size (another variant) is not matched.
    assert hardware.catalog_profile_for("NVIDIA GeForce RTX 4060", 16_380) is None
    assert hardware.catalog_profile_for("Bilinmeyen Kart", 8000) is None


def test_the_measured_profile_carries_spec_values_and_says_so() -> None:
    from app.services import hardware

    profile = hardware.measured_profile(
        {
            "name": "NVIDIA GeForce RTX 4060",
            "backend": "cuda",
            "accelerator_memory_mb": 8188,
            "cpu_cores": 16,
            "system_ram_mb": 15796,
        }
    )
    assert profile is not None
    assert profile.memory_bandwidth_gbps == 272.0 and profile.tdp_watts == 115
    assert profile.cpu_cores == 16 and profile.system_ram_mb == 15796
    codes = {note.code: note for note in profile.notes}
    assert "measured_profile" in codes
    assert codes["spec_from_catalog"].detail["variant"] == "bandwidth_tdp"

    # Unmeasured fields are not made up: no memory means no profile, no cores means None.
    assert hardware.measured_profile({"name": "x", "backend": "cuda"}) is None
    bare = hardware.measured_profile(
        {"name": "x", "backend": "cuda", "accelerator_memory_mb": 4096}
    )
    assert bare is not None and bare.cpu_cores is None and bare.system_ram_mb is None


def test_catalog_cards_do_not_claim_the_machine_ram_or_cores() -> None:
    from app.services import hardware

    for key in ("rtx-4060-8gb", "rtx-4090-24gb", "h100-80gb"):
        profile = hardware.get_profile(key)
        assert profile is not None and profile.system_ram_mb is None and profile.cpu_cores is None
    h100 = hardware.get_profile("h100-80gb")
    # SXM bandwidth goes with the SXM TDP (not the PCIe one).
    assert h100 is not None and h100.memory_bandwidth_gbps == 3350.0 and h100.tdp_watts == 700
    spark = hardware.get_profile("dgx-spark-gb10-128gb")
    assert spark is not None and spark.accelerator_memory_mb == 124_542


def test_a_hand_entered_profile_is_not_labelled_measured() -> None:
    from app.services import hardware

    profile = hardware.custom_profile(
        name="Benim kartim",
        backend=hardware.ComputeBackend.CUDA,
        accelerator_memory_mb=12_288,
        system_ram_mb=32_768,
        cpu_cores=8,
    )
    assert [note.code for note in profile.notes] == ["custom_profile"]
    assert profile.vendor == "Custom"


async def test_the_measurement_beats_the_configured_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.services import hardware, host_metrics

    monkeypatch.setattr(settings, "default_hardware_profile", "dgx-spark-gb10-128gb")

    async def measured() -> dict[str, Any]:
        return {
            "name": "NVIDIA GB10",
            "backend": "cuda",
            "accelerator_memory_mb": 125_000,
            "unified_memory": True,
            "source": "worker",
        }

    monkeypatch.setattr(host_metrics, "detected_profile", measured)
    profile, source = await hardware.resolve_active_profile()
    assert source == "worker" and profile.accelerator_memory_mb == 125_000

    async def nothing() -> None:
        return None

    monkeypatch.setattr(host_metrics, "detected_profile", nothing)
    profile, source = await hardware.resolve_active_profile()
    assert source == "configured" and profile.key == "dgx-spark-gb10-128gb"
    # An explicit choice in the request takes precedence over everything.
    profile, source = await hardware.resolve_active_profile("rtx-4060-8gb")
    assert source == "configured" and profile.key == "rtx-4060-8gb"


@pytest.mark.parametrize(
    ("backend", "unified", "method", "kind"),
    [
        ("mps", True, None, "process_rss"),
        ("cuda", True, "process", "process_unified"),
        ("cuda", False, "process", "process_allocator"),
        ("cuda", True, "device_delta", "unified_device_delta"),
        ("cuda", True, None, "unified_device_delta"),
        ("cuda", False, "device_delta", "gpu_memory"),
        ("cuda", False, "device_total", "gpu_memory_total"),
    ],
)
def test_the_peak_label_says_what_was_measured(
    backend: str, unified: bool, method: str | None, kind: str
) -> None:
    from app.services.resources import peak_memory_label

    label = peak_memory_label(7000, backend, unified_memory=unified, method=method)
    assert label is not None and label["kind"] == kind
    if backend == "cuda":
        # A Linux/CUDA machine is not labelled with the Mac Metal text.
        assert "Metal" not in label["label"]


def test_the_power_missing_reason_is_not_mac_only() -> None:
    from app.services import dossier, run_report

    assert "Apple MPS)" not in dossier.ENERGY_REASONS["power_not_reported"]
    from pathlib import Path

    text = Path(run_report.__file__).read_text(encoding="utf-8")
    assert "some NVIDIA cards without a power counter" in text


def test_the_model_card_prints_the_carbon_estimate() -> None:
    from app.services import model_card

    context = model_card._CardContext()
    context.job = types.SimpleNamespace(
        template_key="llm-sft-lora",
        provider_kind="local-docker",
        training_backend="hf",
        config_json={"lora_r": 16, "max_seq_length": 4096},
    )
    context.run = types.SimpleNamespace(
        peak_vram_mb=23114,
        duration_seconds=238,
        avg_gpu_utilization=91.0,
        total_steps=25,
        current_step=25,
        current_epoch=0.3,
        final_metrics_json={"train/loss": 1.0},
        repro_json={},
    )
    context.usage = {
        "peak_memory": {"kind": "process_unified"},
        "energy": {
            "measured": True,
            "kwh": 0.0123,
            "coverage_ratio": 0.98,
            "carbon": {"grams_co2e": 5.375, "region": "TR"},
        },
    }
    text = "\n".join(model_card._training_section(context))
    assert "~5.375 g CO2e (TR)" in text
    assert "23114 MiB" in text and "allocator + RSS" in text


async def test_measured_throughput_is_scoped_to_the_model_and_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The speed query is filtered by model and card (it used to be the median of all runs)."""
    from app.services import make_or_buy

    captured: dict[str, str] = {}

    class Session:
        async def execute(self, stmt: Any) -> Any:
            captured["sql"] = str(stmt)

            class Result:
                def all(self) -> list[Any]:
                    return [({"tokens_per_sec": 620.0}, 23000)]

            return Result()

    base_model_id = uuid.uuid4()
    result = await make_or_buy.measured_throughput(
        Session(), base_model_id=base_model_id, gpu_model="NVIDIA GB10"
    )
    assert result["tokens_per_second"] == 620.0
    assert result["base_model_id"] == str(base_model_id) and result["gpu_model"] == "NVIDIA GB10"
    assert "base_model_id" in captured["sql"] and "gpu_model" in captured["sql"]
    # Only completed runs count for speed (the UI says "completed runs").
    assert "training_jobs.status" in captured["sql"]
