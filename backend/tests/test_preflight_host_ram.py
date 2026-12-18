"""Preflight: Unsloth's host RAM need and the model's context limit.

Unsloth checkpointing moves layer boundaries to host RAM. On Arch (15 GB RAM,
8 GB card), with a long context the job fit on the GPU but the container hit the
host RAM limit and was OOMKilled; preflight did not say so.
"""

from __future__ import annotations

import pytest
from app.compute import local_docker
from app.core.config import settings
from app.services.training_jobs import context_length_issue, host_ram_issue
from app.services.vram import ModelShape, estimate_vram

QWEN3_17B = ModelShape(2_031_739_904, 2048, 28, 151_936, 16, 8, 40_960, tied_embeddings=True)
FIELDS = {"max_seq_length", "per_device_batch_size"}


def _estimate(seq: int, backend: str = "unsloth"):  # type: ignore[no-untyped-def]
    return estimate_vram(
        shape=QWEN3_17B,
        quantization="4bit-nf4",
        lora_r=16,
        target_modules=["all-linear"],
        batch_size=1,
        seq_len=seq,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        capacity_mb=7_696,
        backend=backend,
    )


async def _issue(seq: int, backend: str = "unsloth"):  # type: ignore[no-untyped-def]
    return await host_ram_issue(
        _estimate(seq, backend),
        shape=QWEN3_17B,
        batch_size=1,
        seq_len=seq,
        config_fields=FIELDS,
    )


@pytest.fixture
def free_memory(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    def set_free(mb: int) -> None:
        monkeypatch.setattr(local_docker, "available_memory_mb", lambda: mb)

    monkeypatch.setattr(settings, "training_job_memory_headroom_mb", 1536)
    return set_free


async def test_an_automatic_limit_below_the_need_is_a_warning_with_a_fitting_seq(
    free_memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", -1)
    free_memory(5_400)  # on Arch with the desktop open: limit 3,864 MB
    issue = await _issue(32768)
    assert issue is not None
    assert (issue.code, issue.severity) == ("host_ram_tight", "warning")
    assert issue.detail["budget_mb"] == 5_400 - 1536
    assert issue.detail["limit_source"] == "otomatik"
    fitting = issue.fix["max_seq_length"]  # type: ignore[index]
    assert 128 <= fitting < 32768
    assert _estimate(fitting).host_ram_mb <= issue.detail["budget_mb"]  # type: ignore[operator]


async def test_a_fixed_limit_below_the_need_is_an_error(
    free_memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", 4_000)
    free_memory(12_000)
    issue = await _issue(32768)
    assert issue is not None
    assert (issue.code, issue.severity) == ("host_ram_exceeded", "error")
    assert issue.detail["budget_mb"] == 4_000


async def test_without_a_limit_the_free_memory_is_the_budget(
    free_memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", 0)
    free_memory(4_000)
    issue = await _issue(32768)
    assert issue is not None and issue.severity == "warning"
    assert issue.detail["budget_mb"] == 4_000


async def test_a_job_that_fits_gets_no_issue(free_memory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", -1)
    free_memory(12_000)
    assert await _issue(16384) is None


async def test_an_hf_llm_job_is_warned_when_the_desktop_leaves_too_little(
    free_memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-10-13, Arch: free memory 3.9 GB, automatic limit 2,321 MB; a Qwen2.5-1.5B
    bf16 LoRA job was OOMKilled after 4.5 minutes (peak ~2.3 GB)."""
    from app.services.vram import HF_LLM_HOST_BASE_MB

    def hf(seq: int):  # type: ignore[no-untyped-def]
        estimate = estimate_vram(
            shape=QWEN3_17B,
            quantization="none",
            lora_r=16,
            target_modules=["all-linear"],
            batch_size=1,
            seq_len=seq,
            gradient_checkpointing=True,
            optim="paged_adamw_8bit",
            capacity_mb=7_696,
            backend="hf",
            hf_host_ram=True,
        )
        return host_ram_issue(
            estimate, shape=QWEN3_17B, batch_size=1, seq_len=seq, config_fields=FIELDS
        )

    monkeypatch.setattr(settings, "training_job_memory_limit_mb", -1)
    free_memory(3_857)
    issue = await hf(1024)
    assert issue is not None and issue.code == "host_ram_tight"
    assert issue.detail["variant"] == "hf"
    assert issue.detail["estimate_mb"] == round(HF_LLM_HOST_BASE_MB)
    # The need is independent of context: shortening the sequence is not suggested.
    assert issue.fix is None and issue.field is None
    free_memory(8_000)
    assert await hf(1024) is None
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", 2_000)
    exceeded = await hf(1024)
    assert exceeded is not None and exceeded.code == "host_ram_exceeded"


async def test_hugging_face_without_a_host_estimate_is_not_checked(
    free_memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Encoder and full fine-tuning: no host RAM estimate, no made-up warning.
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", 4_000)
    free_memory(2_000)
    assert await _issue(1024, backend="hf") is None


async def test_an_unreadable_host_is_not_guessed(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> int:
        raise OSError("meminfo yok")

    monkeypatch.setattr(settings, "training_job_memory_limit_mb", -1)
    monkeypatch.setattr(local_docker, "available_memory_mb", boom)
    assert await _issue(32768) is None


def test_a_sequence_longer_than_the_model_context_is_a_warning() -> None:
    short_context = ModelShape(1_100_000_000, 2048, 22, 32_000, 32, 4, 2048)
    issue = context_length_issue(short_context, seq_len=4096, config_fields=FIELDS)
    assert issue is not None
    assert (issue.code, issue.severity) == ("seq_exceeds_model_context", "warning")
    assert issue.fix == {"max_seq_length": 2048}
    assert context_length_issue(short_context, seq_len=2048, config_fields=FIELDS) is None
    # No made-up warning for a model whose context is unknown.
    unknown = ModelShape(1_100_000_000, 2048, 22)
    assert context_length_issue(unknown, seq_len=32768, config_fields=FIELDS) is None


async def test_the_suggested_seq_also_fits_a_calibrated_estimate(
    free_memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the measured formula raised the need, the suggested length shrinks by the same ratio."""
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", -1)
    free_memory(5_400)
    plain = await _issue(32768)
    profile = {
        "measured_peaks": [
            {
                "quantization": "4bit-nf4",
                "seq": 4096,
                "batch": 1,
                "peak_mb": 100,
                "backend": "unsloth",
                "device": "cuda",
                "host_ram_peak_mb": round(_estimate(4096).host_ram_mb * 1.3),  # type: ignore[operator]
            }
        ]
    }
    calibrated_estimate = estimate_vram(
        shape=QWEN3_17B,
        quantization="4bit-nf4",
        lora_r=16,
        target_modules=["all-linear"],
        batch_size=1,
        seq_len=32768,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        capacity_mb=7_696,
        backend="unsloth",
        profile=profile,
    )
    issue = await host_ram_issue(
        calibrated_estimate, shape=QWEN3_17B, batch_size=1, seq_len=32768, config_fields=FIELDS
    )
    assert issue is not None and plain is not None
    fitting = issue.fix["max_seq_length"]  # type: ignore[index]
    assert fitting < plain.fix["max_seq_length"]  # type: ignore[index]
    refit = estimate_vram(
        shape=QWEN3_17B,
        quantization="4bit-nf4",
        lora_r=16,
        target_modules=["all-linear"],
        batch_size=1,
        seq_len=fitting,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        capacity_mb=7_696,
        backend="unsloth",
        profile=profile,
    )
    assert refit.host_ram_mb <= issue.detail["budget_mb"]  # type: ignore[operator]
