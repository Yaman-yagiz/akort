"""Degerlendirme her iki yolda da taban modeli cozmeli.

Canli yasandi: Faz 2 dogrulamasinda bir yargic kosusu
"RuntimeError: Taban model referansi yok." ile dustu.

Model versiyonu uzerinden degerlendirme yapildiginda taban model
bulunuyordu; CHECKPOINT uzerinden yapildiginda bulunmuyordu. LoRA
adaptoru tek basina bir model degildir - uzerine bindigi taban model
olmadan yuklenemez. API 201 donuyor, is kuyruga giriyor ve konteyner
dusuyordu.

Ayni hata sinifi Faz 0'da `resume_from_checkpoint_id` icin de
gorulmustu: bir kod yolunda olan cozumun kardesinde olmamasi. Bu test
iki yolu birbirine BAGLAR.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from app.workers import evaluation_runner

SOURCE = Path(evaluation_runner.__file__).read_text(encoding="utf-8")


def _spec_builder() -> ast.FunctionDef:
    """Spec'i kuran fonksiyonun AST'si."""
    tree = ast.parse(SOURCE)
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef) and "base_model_ref" in {
            target.id
            for stmt in ast.walk(node)
            for target in ast.walk(stmt)
            if isinstance(target, ast.Name)
        }:
            return node  # type: ignore[return-value]
    raise AssertionError("spec kurucu bulunamadi")


def test_both_branches_resolve_the_base_model() -> None:
    """`base_model_ref` HER IKI dalda da atanmali.

    Metin araması degil, AST uzerinde dal karsilastirmasi yapilir:
    `if eval_run.model_version_id: ... elif eval_run.checkpoint_id: ...`
    yapisinin iki govdesinde de atama aranir.
    """
    builder = _spec_builder()
    branch: ast.If | None = None
    for node in ast.walk(builder):
        if isinstance(node, ast.If) and "model_version_id" in ast.unparse(node.test):
            branch = node
            break
    assert branch is not None, "model_version_id dali bulunamadi"

    def assigns_base_model(body: list[ast.stmt]) -> bool:
        return any(
            isinstance(target, ast.Name) and target.id == "base_model_ref"
            for stmt in body
            for sub in ast.walk(stmt)
            if isinstance(sub, ast.Assign)
            for target in sub.targets
        )

    assert assigns_base_model(branch.body), "model versiyonu dalinda taban model cozulmuyor"
    assert branch.orelse, "checkpoint dali yok"
    checkpoint_branch = branch.orelse[0]
    assert isinstance(checkpoint_branch, ast.If)
    assert "checkpoint_id" in ast.unparse(checkpoint_branch.test)
    assert assigns_base_model(checkpoint_branch.body), (
        "checkpoint dalinda taban model COZULMUYOR. LoRA adaptoru tek basina "
        "yuklenemez; is kuyruga girer ve konteyner duser."
    )


def test_the_checkpoint_branch_walks_the_run_and_job_chain() -> None:
    """Zincir: checkpoint -> run -> job -> base_model_id.

    Checkpoint dogrudan bir taban model TASIMAZ; zincir yurunmeli.
    """
    source = inspect.getsource(evaluation_runner)
    checkpoint_section = source.split("elif eval_run.checkpoint_id:", 1)[1]
    checkpoint_section = checkpoint_section.split("# Quantization", 1)[0]
    for needle in ("TrainingRun", "TrainingJob", "base_model_id", "BaseModelCatalog"):
        assert needle in checkpoint_section, f"zincirde {needle} yok"
