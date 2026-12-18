"""The judge's IDENTITY must travel with the scores.

`judge.json` was written to the object store by the container and NOTHING
read it back. Result: a score showed in the UI, and what produced it was
unknown.

That is exactly what the fingerprint is for: if the model, rubric, scale or prompt
changed, scores are NOT COMPARABLE with earlier ones. A fingerprint that is not
shown is close to one that was never computed.
"""

from __future__ import annotations

import inspect
import json
import uuid
from typing import Any

import pytest
from app.core.config import settings
from app.services import evaluation as service
from app.services import storage

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


PAYLOAD: dict[str, Any] = {
    "model_ref": "Qwen/Qwen2.5-0.5B-Instruct",
    "fingerprint": "a1b2c3d4e5f60718",
    "scale": [1, 5],
    "criteria": ["aciklik", "dogruluk"],
    "scored_count": 13,
    "parse_failure_rate": 0.5357,
    "reference_probe_count": 4,
    "reference_mean": 3.75,
}


async def _write(eval_run_id: uuid.UUID, payload: Any) -> None:
    await storage.put_bytes(
        settings.s3_bucket_artifacts,
        service.judge_metadata_key(eval_run_id),
        json.dumps(payload).encode(),
        content_type="application/json",
    )


async def test_the_identity_is_read_back() -> None:
    run_id = uuid.uuid4()
    await _write(run_id, PAYLOAD)
    identity = await service.load_judge_metadata(run_id)
    assert identity is not None
    assert identity["fingerprint"] == "a1b2c3d4e5f60718"
    assert identity["model_ref"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert identity["criteria"] == ["aciklik", "dogruluk"]


async def test_only_identity_fields_are_taken() -> None:
    """Scores are RECOMPUTED in the backend from the predictions.

    The container's counted `scored_count` and `parse_failure_rate` do NOT
    PASS through here; otherwise two separate computations would silently
    overwrite each other and it would be unclear which one is valid.
    """
    run_id = uuid.uuid4()
    await _write(run_id, PAYLOAD)
    identity = await service.load_judge_metadata(run_id)
    assert identity is not None
    assert "scored_count" not in identity
    assert "parse_failure_rate" not in identity


async def test_a_missing_file_is_not_an_error() -> None:
    """With the judge off the file is never created; this is not an error."""
    assert await service.load_judge_metadata(uuid.uuid4()) is None


async def test_an_unreadable_file_does_not_break_scoring() -> None:
    """Broken metadata must not lose the WHOLE evaluation report."""
    run_id = uuid.uuid4()
    await storage.put_bytes(
        settings.s3_bucket_artifacts,
        service.judge_metadata_key(run_id),
        b"{ bozuk json",
        content_type="application/json",
    )
    assert await service.load_judge_metadata(run_id) is None


async def test_the_identity_never_overwrites_the_scores() -> None:
    """The identity is placed NEXT TO the scores, not INSTEAD of them."""
    source = inspect.getsource(service.score_evaluation_run)
    assert '{**results["judge"], **judge_identity}' in source
    # The merge happens only if a `judge` block EXISTS: producing an
    # empty block with the judge off would show an unused measurement
    # as if it had been used.
    assert 'isinstance(results.get("judge"), dict)' in source


def test_both_container_outputs_have_the_same_fallback() -> None:
    """`predictions.jsonl` and `judge.json` get the same fallback.

    Giving a fallback to only one of the sibling files would be exactly the
    drift seen many times in this project.
    """
    from app.workers import evaluation_runner

    # The steps after the container starts are in `_run_launched`, under supervision.
    source = inspect.getsource(evaluation_runner._run_launched)
    assert "predictions.jsonl" in source
    assert "judge.json" in source
    assert "judge_metadata_key" in source


def test_the_container_is_told_where_to_write_it() -> None:
    """The two sides must not compute the same path INDEPENDENTLY.

    The container derived the path with `predictions_key.replace(...)`;
    the backend with `judge_metadata_key()`. Today they gave the same
    result, but when one changed the other would silently diverge - a
    bug class seen many times in this project.
    """
    from pathlib import Path

    from app.workers import evaluation_runner

    spec_source = inspect.getsource(evaluation_runner._build_spec)
    assert '"judge_metadata_key": service.judge_metadata_key(' in spec_source

    evaluator = (
        Path(__file__).resolve().parents[2] / "training" / "evaluation" / "evaluate.py"
    ).read_text(encoding="utf-8")
    # A whitespace-sensitive string search would depend on the formatter; the AST
    # looks at the call ITSELF.
    import ast

    tree = ast.parse(evaluator)
    keys = {
        ast.literal_eval(node.args[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and getattr(node.func.value, "id", "") == "spec"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }
    assert "judge_metadata_key" in keys, "the container does NOT READ the key from the platform"
