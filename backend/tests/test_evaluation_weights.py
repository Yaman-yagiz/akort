"""Evaluation must know WHAT it measures.

The real bug found was a chain of four links:

  1. A checkpoint was saved with `metric_value=None` (when saving fired
     before the first eval).
  2. `_refresh_best_checkpoint` FILTERED these records out and picked none
     of them -> `run.best_checkpoint_id` stayed empty.
  3. `_create_draft_model_version` copied that empty value -> the ModelVersion
     was created without a checkpoint, with no warning.
  4. When `evaluate.py` found nothing to download it SILENTLY fell back to the
     base model and reported the result as if it were the fine-tuned model's.

Live evidence: training reported `eval/accuracy 0.5366` while evaluation said
`accuracy 0.0`; every prediction came out `LABEL_1` - transformers' default
placeholder. 14 of 18 model versions had no checkpoint.
"""

from __future__ import annotations

import inspect
import uuid

import pytest
from app.core.errors import ConflictError
from app.services.evaluation import assert_has_weights


class _Version:
    def __init__(self, checkpoint_id: uuid.UUID | None) -> None:
        self.source_checkpoint_id = checkpoint_id


# --- Link 3/4: refusal at click time ----------------------------------------


def test_a_version_without_a_checkpoint_is_refused() -> None:
    """Producing nothing is right, rather than producing a wrong number."""
    with pytest.raises(ConflictError) as error:
        assert_has_weights(_Version(None))
    assert error.value.code == "version_without_checkpoint"


def test_the_refusal_explains_what_to_do() -> None:
    """A code alone is not enough; the user must know WHAT TO DO."""
    with pytest.raises(ConflictError) as error:
        assert_has_weights(_Version(None))
    message = str(error.value)
    assert "checkpoint" in message.lower()
    assert "again" in message.lower() or "restore" in message.lower()


def test_a_version_with_a_checkpoint_passes() -> None:
    assert assert_has_weights(_Version(uuid.uuid4())) is None


def test_a_deleted_checkpoint_is_also_refused() -> None:
    """The link stays, the object goes.

    Disk cleanup or the retention policy can delete the checkpoint;
    `source_checkpoint_id` still stays set. It happened live: an evaluation
    started after a cleanup was queued, the container started and the error
    only surfaced there. The check must happen at click time.
    """
    from app.services import evaluation

    source = inspect.getsource(evaluation.assert_weights_present)
    assert "deleted_at is not None" in source
    assert "checkpoint_deleted" in source


def test_the_guard_runs_before_the_run_is_queued() -> None:
    """The check must happen BEFORE queueing.

    Being queued and blowing up in the container is still better than
    'silently measuring the wrong thing', but it makes the user wait. The
    check must sit in `create_evaluation_run`, BEFORE the `session.add` line.
    """
    from app.services import evaluation

    source = inspect.getsource(evaluation._create_target_run)
    assert "assert_weights_present(session, version)" in source
    assert source.index("assert_weights_present") < source.index("session.add")


# --- Link 4: the runner must not silently measure another model -------------


def _evaluator_source() -> str:
    return (
        __import__("pathlib")
        .Path(__file__)
        .parents[2]
        .joinpath("training/evaluation/evaluate.py")
        .read_text()
    )


def _function_body(name: str) -> str:
    """The BODY of a function, with its docstring removed.

    Looking at the whole file is misleading: the docstring of `resolve_weights`
    QUOTES the old faulty lines (to explain why it changed). The test must not
    take that quote for "the bug is still there".
    """
    import ast

    tree = ast.parse(_evaluator_source())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    body = node.body[1:] if ast.get_docstring(node) else node.body
    return "\n".join(ast.unparse(stmt) for stmt in body)


def test_the_evaluator_never_falls_back_to_the_base_model_silently() -> None:
    """Three task types fell back in three DIFFERENT ways; all now in one contract.

    - classification: `adapter_dir.exists() else spec["base_model"]`
    - ASR:            `spec.get("base_model") or str(adapter_dir)`
    - LLM:            silently the base model if there is no adapter

    Now all three go through `resolve_weights` and raise RuntimeError if a
    checkpoint was REQUESTED but not downloaded.
    """
    classification = _function_body("evaluate_classification")
    asr = _function_body("evaluate_asr")
    llm = _function_body("load_model_and_tokenizer")

    # The old faulty patterns are not in the BODIES
    assert "adapter_dir.exists()" not in classification
    assert "spec.get('base_model') or str(adapter_dir)" not in asr
    # All three go through the same contract
    for body in (classification, asr, llm):
        assert "resolve_weights" in body


def test_a_missing_download_raises_instead_of_measuring_something_else() -> None:
    body = _function_body("resolve_weights")
    assert "raise RuntimeError" in body
    assert "Could not download the checkpoint" in body


def test_measuring_the_base_model_on_purpose_is_written_down() -> None:
    """If NO checkpoint was requested, the base model is measured - but not silently."""
    body = _function_body("resolve_weights")
    assert "measuring the BASE MODEL" in body
    assert "DO NOT REPRESENT" in body
