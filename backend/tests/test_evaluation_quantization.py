"""The bitsandbytes gate on the evaluation path.

The real complaint: the `evaluation_runs` table was EMPTY. An evaluation failed
5 seconds after it started and the user only saw "Degerlendirme basarisiz
oldu". There were two separate defects:

  1. `evaluate.py` fell back to its own default (`4bit-nf4`) for
     quantization; every run would fail on a node without bitsandbytes.
     The training preflight DID this check, the evaluation path had NONE.
  2. The container output was collected but written nowhere; the workspace
     was deleted too. The error could not be diagnosed.

The check is now in one place (`app.services.nodes`) and both paths go
through it.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.services import nodes
from app.services.evaluation import SERVED_QUANTIZATION, resolve_precision


def resolve_quantization(config: dict[str, Any], node: Any) -> str:
    """Effective quantization of the LLM set (model of unknown size)."""
    return str(resolve_precision(config, node, task_type="llm-sft")["quantization"])


class StubNode:
    def __init__(self, backend: str) -> None:
        self.backend = backend


CUDA = StubNode("cuda")
MPS = StubNode("mps")


# --- Node capability ---------------------------------------------------


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_bitsandbytes_backends_are_supported(backend: str) -> None:
    assert nodes.supports_bitsandbytes(StubNode(backend)) is True


@pytest.mark.parametrize("backend", ["mps", "cpu", "", "metal"])
def test_other_backends_are_not_supported(backend: str) -> None:
    assert nodes.supports_bitsandbytes(StubNode(backend)) is False


def test_unknown_node_is_not_blocked() -> None:
    """If the node is unknown, the job is not rejected on a guess."""
    assert nodes.supports_bitsandbytes(None) is True


# --- Resolving the default ---------------------------------------------


def test_default_is_the_served_precision_on_cuda() -> None:
    """The default is the served precision (bf16); 4-bit only if memory is short.

    It used to be 4-bit on CUDA: the QLoRA adapter scored 1.000 on the 4-bit base
    and 0.470 on the served bf16 base (details in `test_evaluation_precision.py`).
    """
    assert resolve_quantization({}, CUDA) == SERVED_QUANTIZATION


def test_default_never_needs_bitsandbytes_where_it_is_absent() -> None:
    """The run must not fail because of the default."""
    assert resolve_quantization({}, MPS) == SERVED_QUANTIZATION
    assert SERVED_QUANTIZATION not in nodes.BITSANDBYTES_QUANTIZATIONS


@pytest.mark.parametrize("backend_node", [CUDA, MPS, None], ids=["cuda", "mps", "bilinmiyor"])
def test_explicit_choice_is_never_silently_changed(backend_node: Any) -> None:
    """If the user chose explicitly, nothing else is MEASURED.

    Resolving the default by node is safe; changing the user's choice would
    silently alter the measurement.
    """
    assert resolve_quantization({"quantization": "8bit"}, backend_node) == "8bit"


def test_resolved_value_is_always_written() -> None:
    """The script is not allowed to fall back to its own default."""
    for node in (CUDA, MPS, None):
        assert resolve_quantization({}, node)


# --- Configuration scan ------------------------------------------------


def test_quantization_field_is_detected() -> None:
    assert nodes.needs_bitsandbytes({"quantization": "4bit-nf4"}) == ["quantization"]


def test_paged_optimizer_is_detected() -> None:
    assert nodes.needs_bitsandbytes({"optim": "paged_adamw_8bit"}) == ["optim"]


def test_clean_config_needs_nothing() -> None:
    assert nodes.needs_bitsandbytes({"quantization": "none", "optim": "adamw_torch"}) == []


# --- Recording the error output ----------------------------------------


def test_failure_detail_keeps_the_log_tail() -> None:
    """An error that cannot be diagnosed is an error that cannot be fixed."""
    from app.workers.evaluation_runner import _failure_detail

    detail = _failure_detail("Basarisiz oldu.", ["satir 1", "PackageNotFoundError: bitsandbytes"])

    assert "Basarisiz oldu." in detail
    assert "PackageNotFoundError: bitsandbytes" in detail


def test_failure_detail_is_bounded() -> None:
    """Long output must not bloat error_message."""
    from app.workers.evaluation_runner import FAILURE_LOG_CHARS, _failure_detail

    detail = _failure_detail("Basarisiz.", [f"satir {i}" * 40 for i in range(500)])

    assert len(detail) < FAILURE_LOG_CHARS + 500
    # The tail is kept: the error comes at the end.
    assert "satir 499" in detail


def test_failure_detail_without_logs_is_unchanged() -> None:
    from app.workers.evaluation_runner import _failure_detail

    assert _failure_detail("Sadece mesaj.", None) == "Sadece mesaj."
    assert _failure_detail("Sadece mesaj.", []) == "Sadece mesaj."


def test_training_and_evaluation_share_one_source() -> None:
    """Two copies of the same check drift apart over time; that is how this bug was born."""
    from app.services import training_jobs

    assert training_jobs._needs_bitsandbytes is nodes.needs_bitsandbytes
    assert training_jobs.BITSANDBYTES_QUANTIZATIONS is nodes.BITSANDBYTES_QUANTIZATIONS
