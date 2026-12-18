"""LLM evaluation measures at the precision the model is SERVED at (bf16).

Live (2026-10-09, Qwen2.5 1.5B QLoRA adapter, gold set ROUGE-L): 1.000 with the
base loaded in 4-bit, 0.470 with the bf16 base that serving uses, 0.408 in the
vLLM session. Evaluation loaded the base in 4-bit as "same as training" and the
promotion gate saw 1.000. Now the default is bf16; if memory is short, 4-bit
with the reason in the record. Two runs measured at different precisions are
not compared in the promotion gate or in the previous-version comparison.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from .conftest import requires_docker

CUDA = SimpleNamespace(backend="cuda")
MPS = SimpleNamespace(backend="mps")
QWEN_1_5B = 1_543_714_304
QWEN3_8B = 8_190_735_360


def _resolve(config: dict[str, Any], node: Any = CUDA, **kwargs: Any) -> dict[str, Any]:
    from app.services.evaluation import resolve_precision

    options = {"task_type": "llm-sft", "capacity_mb": 8188, **kwargs}
    return resolve_precision(config, node, **options)


def test_the_default_is_the_served_precision_when_it_fits() -> None:
    chosen = _resolve({}, param_count=QWEN_1_5B, trained_quantization="4bit-nf4")
    assert chosen["quantization"] == "none"
    assert chosen["reason"] == "served"
    assert chosen["trained_quantization"] == "4bit-nf4"
    assert chosen["required_mb"] < chosen["capacity_mb"]
    # `auto` is not an explicit choice: same rule.
    assert _resolve({"quantization": "auto"}, param_count=QWEN_1_5B)["quantization"] == "none"


def test_a_model_too_large_for_bf16_is_measured_in_4bit_and_says_why() -> None:
    chosen = _resolve({}, param_count=QWEN3_8B)
    assert chosen["quantization"] == "4bit-nf4"
    assert chosen["reason"] == "too_large"
    assert chosen["required_mb"] > chosen["capacity_mb"]


def test_an_explicit_choice_and_other_machines_and_tasks() -> None:
    assert _resolve({"quantization": "4bit-nf4"}, param_count=QWEN_1_5B) == {
        "quantization": "4bit-nf4",
        "reason": "explicit",
        "trained_quantization": None,
    }
    assert _resolve({}, MPS, param_count=QWEN3_8B)["reason"] == "no_bitsandbytes"
    assert _resolve({}, MPS, param_count=QWEN3_8B)["quantization"] == "none"
    classification = _resolve({}, task_type="text-classification", param_count=QWEN3_8B)
    assert classification["reason"] == "not_applicable"
    # If memory or size is unknown, it does not fall back to 4-bit on a guess.
    assert _resolve({}, capacity_mb=None, param_count=QWEN3_8B)["quantization"] == "none"
    assert _resolve({}, param_count=None)["quantization"] == "none"


def _run(precision: str | None = None) -> Any:
    target = {"precision": {"quantization": precision}} if precision else {}
    return SimpleNamespace(results_json={}, target_json=target)


def test_runs_measured_at_different_precisions_do_not_compare() -> None:
    from app.services.evaluation import measured_precision, precision_mismatch

    llm = SimpleNamespace(task_type="llm-sft", metric_config_json={})
    assert measured_precision(_run("none"), llm) == "none"
    assert measured_precision(_run(), llm) is None, (
        "old run: cannot be assumed without knowing the node"
    )
    assert precision_mismatch(llm, _run("none"), _run("none")) is None
    assert precision_mismatch(llm, _run("none"), _run("4bit-nf4")) == {
        "candidate": "none",
        "other": "4bit-nf4",
    }
    assert precision_mismatch(llm, _run("none"), _run()) == {"candidate": "none", "other": None}
    # The old run was measured with the set's explicit choice.
    explicit = SimpleNamespace(task_type="llm-sft", metric_config_json={"quantization": "none"})
    assert precision_mismatch(explicit, _run("none"), _run()) is None
    # Classification has no precision choice.
    classification = SimpleNamespace(task_type="text-classification", metric_config_json={})
    assert precision_mismatch(classification, _run("none"), _run()) is None


@requires_docker
@pytest.mark.integration
async def test_the_gate_refuses_to_compare_runs_measured_at_different_precisions(
    seeded: dict[str, Any],
) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion
    from app.models.evaluation import EvaluationRun, EvaluationSuite
    from app.models.identity import Project
    from app.models.model import FineTunedModel, ModelVersion
    from app.services import registry
    from sqlalchemy import select

    async with session_scope() as session:
        org_id = (await session.execute(select(Project.org_id).limit(1))).scalar_one()
        project = Project(
            org_id=org_id,
            name=f"hassasiyet-{uuid.uuid4().hex[:6]}",
            slug=f"hassasiyet-{uuid.uuid4().hex[:6]}",
        )
        session.add(project)
        await session.flush()
        dataset = Dataset(
            project_id=project.id,
            name="altin",
            modality="text",
            task_type="llm-sft",
            dataset_format="messages",
            classification="internal",
        )
        session.add(dataset)
        await session.flush()
        dataset_version = DatasetVersion(
            dataset_id=dataset.id, version_no=1, status="ready", row_count=10
        )
        session.add(dataset_version)
        await session.flush()
        suite = EvaluationSuite(
            project_id=project.id,
            name="altin set",
            modality="text",
            task_type="llm-sft",
            dataset_version_id=dataset_version.id,
            metric_config_json={"primary_metric": "rougeL"},
            is_gold=True,
        )
        model = FineTunedModel(
            project_id=project.id, name="soc", task_type="llm-sft", modality="text"
        )
        session.add_all([suite, model])
        await session.flush()
        incumbent = ModelVersion(
            fine_tuned_model_id=model.id, version_no=1, status="promoted", is_mock=False
        )
        candidate = ModelVersion(
            fine_tuned_model_id=model.id, version_no=2, status="validated", is_mock=False
        )
        session.add_all([incumbent, candidate])
        await session.flush()

        def run(version: ModelVersion, rouge: float, precision: str | None) -> EvaluationRun:
            target = {"precision": {"quantization": precision}} if precision else {}
            return EvaluationRun(
                suite_id=suite.id,
                project_id=project.id,
                model_version_id=version.id,
                status="completed",
                results_json={"rougeL": rouge},
                target_json=target,
                finished_at=utcnow(),
            )

        # The old result (4-bit base, precision not recorded) is higher than the bf16 measurement.
        session.add_all([run(incumbent, 1.0, None), run(candidate, 0.97, "none")])
        await session.flush()
        gate = await registry._evaluate_gold_gate(session, candidate)
        assert gate.allowed is False and gate.requires_override is True
        assert gate.reason_parts == [
            {"code": "precision_mismatch", "params": {"candidate": "none", "variant": "unrecorded"}}
        ]

        # Once the current version is re-measured at the same precision, the gate compares.
        session.add(run(incumbent, 0.47, "none"))
        await session.flush()
        gate = await registry._evaluate_gold_gate(session, candidate)
        assert gate.allowed is True
        assert gate.reason_parts[0]["code"] == "better"
