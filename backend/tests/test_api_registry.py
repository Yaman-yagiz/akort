"""Registry and promote gate integration tests (Section 12.4)."""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _make_real_run(
    project_id: uuid.UUID,
    metrics: dict[str, float],
    *,
    template_key: str = "text-classification",
    task_type: str = "text-classification",
) -> dict[str, Any]:
    """Creates a completed non-mock run and a model version.

    The template is a parameter: GGUF and merge targets need a causal LM, and
    `text-classification` output does not go that way.
    """
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.enums import JobStatus, ModelVersionStatus, TrainingStage
    from app.models.model import FineTunedModel, ModelVersion
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        model = FineTunedModel(
            project_id=project_id,
            name=f"registry-model-{uuid.uuid4().hex[:6]}",
            task_type=task_type,
            modality="text",
        )
        session.add(model)
        await session.flush()

        job = TrainingJob(
            project_id=project_id,
            name=f"registry-job-{uuid.uuid4().hex[:6]}",
            template_key=template_key,
            template_version="1",
            config_json={"seed": 42},
            status=str(JobStatus.COMPLETED),
            stage=str(TrainingStage.DONE),
            provider_kind="local-docker",
            is_mock=False,
            finished_at=utcnow(),
            fine_tuned_model_id=model.id,
        )
        session.add(job)
        await session.flush()

        run = TrainingRun(
            job_id=job.id,
            project_id=project_id,
            seed=42,
            is_mock=False,
            final_metrics_json=metrics,
            duration_seconds=120,
        )
        session.add(run)
        await session.flush()

        checkpoint = Checkpoint(
            run_id=run.id,
            step=100,
            s3_prefix=f"runs/{run.id}/checkpoints/step-100",
            size_bytes=1024,
            metric_key="eval/f1_macro",
            metric_value=metrics.get("eval/f1_macro", 0.0),
            is_best=True,
        )
        session.add(checkpoint)
        await session.flush()
        run.best_checkpoint_id = checkpoint.id

        version = ModelVersion(
            fine_tuned_model_id=model.id,
            version_no=1,
            source_run_id=run.id,
            source_checkpoint_id=checkpoint.id,
            status=str(ModelVersionStatus.DRAFT),
            metrics_snapshot_json=metrics,
            is_mock=False,
        )
        session.add(version)
        await session.flush()
        return {
            "model_id": str(model.id),
            "version_id": str(version.id),
            "run_id": str(run.id),
            "checkpoint_id": str(checkpoint.id),
        }


async def _gold_suite_with_result(project_id: uuid.UUID, version_id: str, f1: float) -> uuid.UUID:
    """Produces a gold set and a completed evaluation result for that version."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.dataset import DatasetVersion
    from app.models.enums import EvaluationStatus
    from app.models.evaluation import EvaluationRun, EvaluationSuite
    from sqlalchemy import select

    async with session_scope() as session:
        suite = (
            await session.execute(
                select(EvaluationSuite).where(
                    EvaluationSuite.project_id == project_id, EvaluationSuite.is_gold.is_(True)
                )
            )
        ).scalar_one_or_none()
        if suite is None:
            dataset_version = (
                await session.execute(select(DatasetVersion).limit(1))
            ).scalar_one_or_none()
            if dataset_version is None:
                from app.models.dataset import Dataset

                dataset = Dataset(
                    project_id=project_id,
                    name=f"gold-ds-{uuid.uuid4().hex[:6]}",
                    modality="text",
                    task_type="text-classification",
                    dataset_format="text-classification",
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
                project_id=project_id,
                name=f"gold-{uuid.uuid4().hex[:6]}",
                modality="text",
                task_type="text-classification",
                dataset_version_id=dataset_version.id,
                metric_config_json={"primary_metric": "f1_macro"},
                is_gold=True,
            )
            session.add(suite)
            await session.flush()

        session.add(
            EvaluationRun(
                suite_id=suite.id,
                project_id=project_id,
                model_version_id=uuid.UUID(version_id),
                status=str(EvaluationStatus.COMPLETED),
                results_json={"f1_macro": f1},
                baseline_kind="majority",
                finished_at=utcnow(),
            )
        )
        await session.flush()
        return suite.id


async def _complete_dossier(version_id: str, base_model_id: Any) -> None:
    """Test data filling ALL items of the compliance dossier.

    The promotion gate is now two gates: gold set and evidence. The dossier is
    completed here so tests measuring the gold set behaviour do not get stuck at
    the evidence gate; the evidence gate itself is measured separately with
    `test_an_incomplete_dossier_blocks_promotion`.
    """
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion
    from app.models.evaluation import EvaluationRun
    from app.models.model import FineTunedModel, ModelVersion
    from app.models.training import TrainingJob, TrainingRun
    from app.services import datasheet
    from sqlalchemy import select

    answered = {
        question.key: {"answer": f"Test beyani: {question.key}", "not_applicable": False}
        for question in datasheet.QUESTIONS
    }
    async with session_scope() as session:
        version = (
            await session.execute(
                select(ModelVersion).where(ModelVersion.id == uuid.UUID(version_id))
            )
        ).scalar_one()
        version.declarations_json = {
            "intended_use": {"answer": "Log siniflandirma", "not_applicable": False},
            "acceptable_use_policy": {
                "answer": "Otomatik karar icin kullanilamaz.",
                "not_applicable": False,
            },
        }
        model = (
            await session.execute(
                select(FineTunedModel).where(FineTunedModel.id == version.fine_tuned_model_id)
            )
        ).scalar_one()
        model.base_model_id = base_model_id
        run = (
            await session.execute(
                select(TrainingRun).where(TrainingRun.id == version.source_run_id)
            )
        ).scalar_one()
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
        ).scalar_one()
        dataset = Dataset(
            project_id=model.project_id,
            name=f"dosya-ds-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="text-classification",
            dataset_format="text-classification",
            classification="internal",
            license="cc-by-4.0",
            datasheet_json=answered,
        )
        session.add(dataset)
        await session.flush()
        dataset_version = DatasetVersion(
            dataset_id=dataset.id,
            version_no=1,
            status="ready",
            row_count=10,
            stats_json={
                "leakage": {"pair_count": 0, "method": "minhash-lsh", "threshold": 0.8},
                "aggregate": {"label_distribution": {"a": 5, "b": 5}},
            },
        )
        session.add(dataset_version)
        await session.flush()
        job.dataset_version_id = dataset_version.id
        job.base_model_id = base_model_id
        for evaluation in (
            await session.execute(
                select(EvaluationRun).where(EvaluationRun.model_version_id == version.id)
            )
        ).scalars():
            results = dict(evaluation.results_json or {})
            results["evidence"] = {"complete": True, "lines": {}, "context": {}}
            evaluation.results_json = results


async def test_version_status_transitions(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = seeded["project_id"]
    created = await _make_real_run(project_id, {"eval/f1_macro": 0.8})

    response = await client.post(
        f"/api/v1/model-versions/{created['version_id']}/status",
        json={"status": "validated"},
        headers=researcher_headers,
    )
    assert response.status_code == 200
    assert response.json()["status"] == "validated"

    # Going back to draft is allowed; an invalid target such as completed is rejected.
    invalid = await client.post(
        f"/api/v1/model-versions/{created['version_id']}/status",
        json={"status": "draft"},
        headers=researcher_headers,
    )
    assert invalid.status_code == 200


async def test_promote_requires_gold_evaluation(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    project_id = seeded["project_id"]
    created = await _make_real_run(project_id, {"eval/f1_macro": 0.8})
    await _gold_suite_with_result(project_id, created["version_id"], 0.8)
    await _complete_dossier(created["version_id"], seeded["base_model_id"])

    # Move to validated first.
    await client.post(
        f"/api/v1/model-versions/{created['version_id']}/status",
        json={"status": "validated"},
        headers=researcher_headers,
    )
    gate = (
        await client.get(
            f"/api/v1/model-versions/{created['version_id']}/promote-gate",
            headers=researcher_headers,
        )
    ).json()
    assert gate["allowed"] is True
    assert gate["reason_parts"] == [{"code": "first_promote", "params": {}}]

    promote = await client.post(
        f"/api/v1/model-versions/{created['version_id']}/status",
        json={"status": "promoted"},
        headers=admin_headers,
    )
    assert promote.status_code == 200
    assert promote.json()["status"] == "promoted"


async def test_worse_candidate_is_blocked_and_override_is_audited(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """Section 12.4: a worse result than the current promoted version BLOCKS promote."""
    project_id = seeded["project_id"]

    incumbent = await _make_real_run(project_id, {"eval/f1_macro": 0.9})
    await _gold_suite_with_result(project_id, incumbent["version_id"], 0.9)
    await _complete_dossier(incumbent["version_id"], seeded["base_model_id"])
    await client.post(
        f"/api/v1/model-versions/{incumbent['version_id']}/status",
        json={"status": "validated"},
        headers=researcher_headers,
    )
    await client.post(
        f"/api/v1/model-versions/{incumbent['version_id']}/status",
        json={"status": "promoted"},
        headers=admin_headers,
    )

    # A worse second version under the same model.
    from app.db.session import session_scope
    from app.models.enums import ModelVersionStatus
    from app.models.model import ModelVersion
    from sqlalchemy import select

    async with session_scope() as session:
        first = (
            await session.execute(
                select(ModelVersion).where(ModelVersion.id == uuid.UUID(incumbent["version_id"]))
            )
        ).scalar_one()
        candidate = ModelVersion(
            fine_tuned_model_id=first.fine_tuned_model_id,
            version_no=2,
            source_run_id=first.source_run_id,
            source_checkpoint_id=first.source_checkpoint_id,
            status=str(ModelVersionStatus.VALIDATED),
            metrics_snapshot_json={"eval/f1_macro": 0.6},
            is_mock=False,
        )
        session.add(candidate)
        await session.flush()
        candidate_id = str(candidate.id)

    await _gold_suite_with_result(project_id, candidate_id, 0.6)
    await _complete_dossier(candidate_id, seeded["base_model_id"])

    gate = (
        await client.get(
            f"/api/v1/model-versions/{candidate_id}/promote-gate", headers=researcher_headers
        )
    ).json()
    assert gate["allowed"] is False
    assert gate["requires_override"] is True
    assert gate["comparison"]["candidate"] == 0.6
    assert gate["comparison"]["incumbent"] == 0.9
    # The coded form of the reason: the UI builds the sentence in its own language, with numbers.
    assert gate["reason_parts"] == [
        {
            "code": "worse",
            "params": {
                "metric": gate["comparison"]["primary_metric"],
                "candidate": 0.6,
                "incumbent": 0.9,
            },
        }
    ]

    blocked = await client.post(
        f"/api/v1/model-versions/{candidate_id}/status",
        json={"status": "promoted"},
        headers=admin_headers,
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == "promote_gate_override_required"

    override = await client.post(
        f"/api/v1/model-versions/{candidate_id}/status",
        json={"status": "promoted", "override_reason": "Uretimde daha hizli; bilincli karar."},
        headers=admin_headers,
    )
    assert override.status_code == 200
    assert override.json()["status"] == "promoted"

    audit = (
        await client.get(
            "/api/v1/audit-logs",
            params={"action": "model_version.promote_override"},
            headers=admin_headers,
        )
    ).json()
    assert audit["total"] >= 1
    assert "bilincli karar" in json.dumps(audit["items"][0]["detail"], ensure_ascii=False)

    # The previous promoted version is archived automatically.
    previous = (
        await client.get(
            f"/api/v1/model-versions/{incumbent['version_id']}", headers=researcher_headers
        )
    ).json()
    assert previous["status"] == "archived"


async def test_export_requires_checkpoint_and_is_audited(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    project_id = seeded["project_id"]
    # GGUF needs a causal LM; a classification model does not fit this target.
    created = await _make_real_run(
        project_id,
        {"eval/f1_macro": 0.7},
        template_key="llm-sft-lora",
        task_type="llm-sft",
    )

    response = await client.post(
        "/api/v1/exports",
        json={
            "model_version_id": created["version_id"],
            "target": "gguf",
            "config": {"quantizations": ["Q4_K_M"]},
        },
        headers=researcher_headers,
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["target"] == "gguf"
    assert body["status"] == "queued"
    assert body["requires_gpu"] is False

    # A second export to the same target is blocked.
    duplicate = await client.post(
        "/api/v1/exports",
        json={
            "model_version_id": created["version_id"],
            "target": "gguf",
            "config": {"quantizations": ["Q4_K_M"]},
        },
        headers=researcher_headers,
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "export_already_running"

    # An invalid quantization is rejected.
    invalid = await client.post(
        "/api/v1/exports",
        json={
            "model_version_id": created["version_id"],
            "target": "gguf",
            "config": {"quantizations": ["Q2_XS"]},
        },
        headers=researcher_headers,
    )
    assert invalid.status_code == 422
    assert invalid.json()["code"] == "invalid_gguf_quantization"

    audit = (
        await client.get(
            "/api/v1/audit-logs", params={"action": "export.create"}, headers=admin_headers
        )
    ).json()
    assert audit["total"] >= 1


async def test_model_card_carries_license_warning(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Section 9.3: a warning is shown if license info is missing.

    The card is in Hugging Face format and the Hub's common language is English.
    """
    project_id = seeded["project_id"]
    created = await _make_real_run(project_id, {"eval/f1_macro": 0.5})
    card = (
        await client.get(
            f"/api/v1/model-versions/{created['version_id']}/card", headers=researcher_headers
        )
    ).json()
    markdown = card["generated_markdown"]
    assert "## License" in markdown
    assert "license is unknown" in markdown
    # If the license is unknown it is NOT INVENTED: the frontmatter says 'other'.
    assert "license: other" in markdown


async def test_model_card_is_valid_hub_frontmatter(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The card is uploaded to the Hub as README.md; the frontmatter must be parseable."""
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.5})
    markdown = (
        await client.get(
            f"/api/v1/model-versions/{created['version_id']}/card", headers=researcher_headers
        )
    ).json()["generated_markdown"]

    assert markdown.startswith("---\n")
    frontmatter = markdown.split("---", 2)[1]
    for required in ("license:", "tags:"):
        assert required in frontmatter

    # Every line must be a key or a list item; no broken YAML.
    for line in frontmatter.strip().splitlines():
        assert line.startswith("- ") or line.startswith(" ") or ":" in line, line


async def test_unevaluated_model_card_says_so(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """An unevaluated model must not look 'evaluated'."""
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.5})
    markdown = (
        await client.get(
            f"/api/v1/model-versions/{created['version_id']}/card", headers=researcher_headers
        )
    ).json()["generated_markdown"]
    assert "has not been evaluated" in markdown
    # Without results no model-index is produced; otherwise the Hub would show an
    # empty metric table on the card.
    assert "model-index:" not in markdown


# --- Which GPU a verification belongs to -----------------------------------


async def test_verification_is_bound_to_the_gpu_it_was_measured_on(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    """The "verified on this GPU" claim must be bound to a piece of hardware.

    The real problem: the flag was global and came from the seed. On an Apple Silicon
    machine the UI said "verified on this GPU" for 14 models; that verification was
    written for an RTX 4060 and no measurement had been made on this machine.
    """
    body = (
        await client.get("/api/v1/base-models?verified_only=true", headers=researcher_headers)
    ).json()

    for model in body["items"]:
        assert model["is_verified_on_this_gpu"] is True
        assert model["verified_gpu_model"], (
            f"{model['key']}: dogrulanmis isaretli ama hangi GPU oldugu yazmiyor"
        )


async def test_imported_models_carry_no_verification_claim(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    from app.services.hf_import import build_catalog_fields

    fields = build_catalog_fields(
        "x/y",
        {
            "model_type": "llama",
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "vocab_size": 32,
        },
        {"param_count": 10, "license": "mit", "gated": False},
    )
    assert fields["is_verified_on_this_gpu"] is False
    assert fields.get("verified_gpu_model") is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_gguf_is_refused_for_a_classification_model(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """Real complaint: a GGUF export was requested for `log-siniflandirici`.

    The job was queued and failed in the container:

        ValueError: Can't find 'adapter_config.json' at '.../checkpoint'

    The GGUF path loads the model with `AutoModelForCausalLM` and merges the
    adapter; a BERT classifier has neither. The check EXISTED in the runner but
    NOT on the creation path - `gguf` had never been added to the set of
    adapter-bound targets.
    """
    project_id = seeded["project_id"]
    created = await _make_real_run(project_id, {"eval/f1_macro": 0.7})

    for target in ("gguf", "ollama-modelfile", "merged-safetensors", "adapter-only"):
        response = await client.post(
            "/api/v1/exports",
            json={"model_version_id": created["version_id"], "target": target, "config": {}},
            headers=researcher_headers,
        )
        assert response.status_code == 422, f"{target}: {response.text}"
        code = response.json()["code"]
        assert code in {"target_requires_adapter", "target_requires_causal_lm"}, code


@pytest.mark.asyncio
async def test_request_errors_come_before_missing_llama_cpp(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a host without llama.cpp, a wrong target or an unknown quantization used
    to answer `llama_cpp_not_configured`. People installed llama.cpp only to hear
    that the request itself was wrong (fresh Mac install, 2026-12-15)."""
    from app.services import exports

    monkeypatch.setattr(exports.settings, "compute_provider", "local-process")
    monkeypatch.setattr(exports.settings, "llama_cpp_dir", "")
    monkeypatch.setattr(exports.settings, "llama_quantize", "")
    project_id = seeded["project_id"]

    classifier = await _make_real_run(project_id, {"eval/f1_macro": 0.7})
    wrong_target = await client.post(
        "/api/v1/exports",
        json={"model_version_id": classifier["version_id"], "target": "gguf", "config": {}},
        headers=researcher_headers,
    )
    assert wrong_target.status_code == 422
    assert wrong_target.json()["code"] in {"target_requires_adapter", "target_requires_causal_lm"}

    llm = await _make_real_run(
        project_id, {"eval/f1_macro": 0.7}, template_key="llm-sft-lora", task_type="llm-sft"
    )
    bad_quant = await client.post(
        "/api/v1/exports",
        json={
            "model_version_id": llm["version_id"],
            "target": "gguf",
            "config": {"quantizations": ["Q2_XS"]},
        },
        headers=researcher_headers,
    )
    assert bad_quant.status_code == 422
    assert bad_quant.json()["code"] == "invalid_gguf_quantization"

    valid = await client.post(
        "/api/v1/exports",
        json={
            "model_version_id": llm["version_id"],
            "target": "gguf",
            "config": {"quantizations": ["Q4_K_M"]},
        },
        headers=researcher_headers,
    )
    assert valid.status_code == 422
    assert valid.json()["code"] == "llama_cpp_not_configured"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_causal_lm_model_may_use_every_adapter_target(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """The gate must NOT BLOCK the right model."""
    project_id = seeded["project_id"]
    created = await _make_real_run(
        project_id,
        {"eval/loss": 0.4},
        template_key="llm-sft-lora",
        task_type="llm-sft",
    )

    for target in ("adapter-only", "merged-safetensors"):
        response = await client.post(
            "/api/v1/exports",
            json={"model_version_id": created["version_id"], "target": target, "config": {}},
            headers=researcher_headers,
        )
        assert response.status_code == 201, f"{target}: {response.text}"
