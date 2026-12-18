"""vLLM session host RAM: not started if it does not fit the automatic limit; said if killed.

Live (2026-10-13, Arch, desktop running): free memory 3,778 MB, automatic limit
2,242 MB. vLLM (Qwen2.5-1.5B + LoRA) rose to 2,958 MB while loading and was
OOMKilled 50 s later; the record only said "Cikarim motoru hazir olmadan
kapandi".
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from app.compute.base import HOST_OOM_LIMIT_MESSAGE, RunOutcome, RunSpec
from app.compute.local_docker import (
    VLLM_SESSION_HOST_MIN_MB,
    HostMemoryTooLow,
    assert_session_host_memory,
)


def _spec(image: str = "akort/inference-vllm:1", template: str = "inference-vllm") -> RunSpec:
    return RunSpec(
        job_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        template_key=template,
        image_ref=image,
        entrypoint="python -u /app/serve.py",
        config={},
        workspace_path="/tmp/x",  # noqa: S108
        job_token="t",
        gpu_required=True,
    )


def test_a_session_that_cannot_load_under_the_automatic_limit_is_not_started() -> None:
    with pytest.raises(HostMemoryTooLow) as caught:
        assert_session_host_memory(_spec(), 2242, "otomatik", 3778)
    assert f"~{VLLM_SESSION_HOST_MIN_MB} MB" in str(caught.value)
    assert "2242 MB" in str(caught.value)


def test_the_vllm_ready_export_check_is_held_to_the_same_rule() -> None:
    """Export verification opens the same engine; the rule existed only for sessions.

    Live (Arch, 2026-10-25): free memory 3,399 MB, automatic limit 2,048 MB; the container
    was started and failed for lack of memory (no reason beyond "OOM" was written).
    """
    spec = _spec(image="akort/export-vllm-check:1", template="export-vllm-ready")
    with pytest.raises(HostMemoryTooLow) as caught:
        assert_session_host_memory(spec, 2048, "otomatik", 3399)
    message = str(caught.value)
    assert message.startswith("The vLLM-ready check")
    assert f"~{VLLM_SESSION_HOST_MIN_MB} MB" in message and "2048 MB" in message
    assert_session_host_memory(spec, VLLM_SESSION_HOST_MIN_MB, "otomatik", 4800)


@pytest.mark.parametrize(
    ("spec", "limit", "source"),
    [
        (_spec(), 3500, "otomatik"),  # fits
        (_spec(), 2242, "sabit"),  # the admin's decision
        (_spec(), None, "kapali"),
        (_spec(image="akort/rag-index:1", template="inference-pooling"), 1500, "otomatik"),
        (_spec(image="akort/training-llm-sft-lora:1", template="llm-sft-lora"), 1500, "otomatik"),
    ],
)
def test_other_limits_and_engines_are_left_alone(spec: RunSpec, limit: Any, source: str) -> None:
    assert_session_host_memory(spec, limit, source, 4000)


class _Exited:
    def __init__(self, outcome: RunOutcome | None) -> None:
        self.outcome = outcome

    async def wait(self, handle: str) -> RunOutcome:
        if self.outcome is None:
            raise RuntimeError("no container")
        return self.outcome


async def test_an_engine_killed_at_the_host_limit_says_so() -> None:
    from app.workers.inference_runner import _host_oom_message

    killed = RunOutcome(
        exit_code=2,
        error_code="oom",
        error_message="",
        detail={"host_oom": True, "memory_limit_mb": 2242},
    )
    assert await _host_oom_message(_Exited(killed), "h") == HOST_OOM_LIMIT_MESSAGE.format(  # type: ignore[arg-type]
        limit_mb=2242
    )
    plain = RunOutcome(exit_code=1, error_code="runtime", error_message="", detail={})
    assert await _host_oom_message(_Exited(plain), "h") is None  # type: ignore[arg-type]
    # If the state cannot be read nothing is made up: the generic "kapandi" sentence stays.
    assert await _host_oom_message(_Exited(None), "h") is None  # type: ignore[arg-type]


def test_the_session_host_oom_sentence_is_translated() -> None:
    from app.services import failure_text

    found = failure_text.recognize(HOST_OOM_LIMIT_MESSAGE.format(limit_mb=2242))
    assert found is not None
    assert found[0] == "host_oom"


def test_a_trtllm_session_needs_room_for_its_weights_in_host_ram() -> None:
    """TensorRT-LLM loads weights into CPU memory first (live 2026-10-13: worker OOMKilled)."""
    from app.schemas.inference import SessionConfig
    from app.services import inference_engines

    needed = inference_engines.trtllm_host_mb({"param_count": 1_540_000_000}, SessionConfig())
    assert needed == inference_engines.TRTLLM_HOST_BASE_MB + int(1_540_000_000 * 2 / 2**20)
    assert inference_engines.trtllm_host_mb({}, SessionConfig()) is None
    spec = _spec(image="akort/inference-trtllm:1", template="inference-tensorrt-llm")
    spec.config["host_memory_min_mb"] = needed
    with pytest.raises(HostMemoryTooLow) as caught:
        assert_session_host_memory(spec, 4126, "otomatik", 5626)
    assert f"The TensorRT-LLM session needs ~{needed} MB" in str(caught.value)
    assert_session_host_memory(spec, needed + 100, "otomatik", 8000)
    # If the model size is unknown, no fixed value is made up for TensorRT-LLM.
    assert_session_host_memory(
        _spec(image="akort/inference-trtllm:1", template="inference-tensorrt-llm"),
        1500,
        "otomatik",
        3000,
    )
