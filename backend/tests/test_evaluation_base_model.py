"""Evaluation must resolve the base model on both paths.

It happened live: during Phase 2 verification a judge run failed with
"RuntimeError: Taban model referansi yok.".

When evaluating via a model version the base model was found; via a
CHECKPOINT it was not. A LoRA adapter is not a model on its own - it cannot be
loaded without the base model it sits on. The API returned 201, the job was
queued and the container failed.

The same bug class was seen in Phase 0 for `resume_from_checkpoint_id`: a fix
present in one code path but missing from its sibling. This test TIES the two
paths together.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from app.workers import evaluation_runner

SOURCE = Path(evaluation_runner.__file__).read_text(encoding="utf-8")


def _spec_builder() -> ast.FunctionDef:
    """The AST of the function that builds the spec."""
    tree = ast.parse(SOURCE)
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef) and "base_model_ref" in {
            target.id
            for stmt in ast.walk(node)
            for target in ast.walk(stmt)
            if isinstance(target, ast.Name)
        }:
            return node  # type: ignore[return-value]
    raise AssertionError("spec builder not found")


def test_both_branches_resolve_the_base_model() -> None:
    """`base_model_ref` must be assigned in BOTH branches.

    Not a text search but a branch comparison on the AST: the assignment is
    looked for in both bodies of the
    `if eval_run.model_version_id: ... elif eval_run.checkpoint_id: ...` structure.
    """
    builder = _spec_builder()
    branch: ast.If | None = None
    for node in ast.walk(builder):
        if isinstance(node, ast.If) and "model_version_id" in ast.unparse(node.test):
            branch = node
            break
    assert branch is not None, "model_version_id branch not found"

    def assigns_base_model(body: list[ast.stmt]) -> bool:
        return any(
            isinstance(target, ast.Name) and target.id == "base_model_ref"
            for stmt in body
            for sub in ast.walk(stmt)
            if isinstance(sub, ast.Assign)
            for target in sub.targets
        )

    assert assigns_base_model(branch.body), (
        "the base model is not resolved in the model version branch"
    )
    assert branch.orelse, "no checkpoint branch"
    checkpoint_branch = branch.orelse[0]
    assert isinstance(checkpoint_branch, ast.If)
    assert "checkpoint_id" in ast.unparse(checkpoint_branch.test)
    assert assigns_base_model(checkpoint_branch.body), (
        "the base model is NOT RESOLVED in the checkpoint branch. A LoRA adapter cannot "
        "be loaded on its own; the job is queued and the container crashes."
    )


def test_the_checkpoint_branch_walks_the_run_and_job_chain() -> None:
    """Chain: checkpoint -> run -> job -> base_model_id.

    A checkpoint does NOT CARRY a base model directly; the chain must be walked.
    """
    source = inspect.getsource(evaluation_runner)
    checkpoint_section = source.split("elif eval_run.checkpoint_id:", 1)[1]
    checkpoint_section = checkpoint_section.split("# Quantization", 1)[0]
    for needle in ("TrainingRun", "TrainingJob", "base_model_id", "BaseModelCatalog"):
        assert needle in checkpoint_section, f"{needle} not in the chain"
