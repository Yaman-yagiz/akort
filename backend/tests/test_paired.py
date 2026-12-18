"""Paired comparison: the per-sample difference decides, on the same samples."""

from __future__ import annotations

import math
import random
import uuid
from typing import Any

import pytest
from app.services import comparison as cmp
from app.services import paired
from app.services import uncertainty as unc
from app.services.evaluation import LOSS_SCOPE_COMPLETION, score_classification, score_llm

from .conftest import requires_docker


def _llm_rows(
    seed: int, n: int = 60, *, scope: str = LOSS_SCOPE_COMPLETION
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    answers = ["Ankara", "İstanbul", "IRMAK", "kırk iki", "evet"]
    rows = []
    for index in range(n):
        reference = rng.choice(answers)
        variants = [reference, reference.upper(), f"{reference}.", rng.choice(answers)]
        rows.append(
            {
                "id": index,
                "y_true": reference,
                "y_pred": rng.choice(variants),
                "loss": rng.uniform(0.4, 2.5),
                "loss_scope": scope,
                "judge_score": float(rng.randint(1, 5)),
                "judge_scores": {"accuracy": rng.randint(1, 5)},
            }
        )
    return rows


def _classification_rows(seed: int, n: int = 80) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    labels = ["olumlu", "olumsuz", "nötr"]
    rows = []
    for index in range(n):
        actual = rng.choice(labels)
        predicted = actual if rng.random() < 0.7 else rng.choice([*labels, "çözülemedi"])
        rows.append({"id": f"r{index}", "y_true": actual, "y_pred": predicted})
    return rows


def _indexed(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed = paired.index_rows(rows)
    assert indexed is not None
    return indexed


# --- Parity with the scorers ------------------------------------------------


@pytest.mark.parametrize(
    "metric",
    [
        "exact_match",
        "exact_match_normalized",
        "eval_loss",
        "perplexity",
        "judge_score",
    ],
)
def test_llm_statistics_give_the_scorers_number_on_the_whole_file(metric: str) -> None:
    """A paired verdict on a metric is only meaningful if it is THE SAME metric."""
    rows = _llm_rows(seed=1)
    results = score_llm(rows)
    value = paired.whole_file_value(rows, metric)
    assert value is not None
    # The scorers round (judge mean to 4 places, the rest to 6).
    assert value == pytest.approx(float(results[metric]), abs=1e-4)


def test_full_sequence_loss_has_its_own_key_like_the_scorer() -> None:
    rows = _llm_rows(seed=2, scope="full_sequence")
    results = score_llm(rows)
    assert "eval_loss_full_sequence" in results
    assert paired.whole_file_value(rows, "eval_loss_full_sequence") == pytest.approx(
        results["eval_loss_full_sequence"], abs=1e-6
    )
    # The completion-scope key does not exist for these rows; no number is made up.
    assert paired.whole_file_value(rows, "eval_loss") is None


@pytest.mark.parametrize("metric", ["accuracy", "f1_macro", "f1_micro", "f1_weighted"])
def test_classification_statistics_give_the_scorers_number(metric: str) -> None:
    rows = _classification_rows(seed=3)
    results = score_classification(
        rows, domain="general", tpr_targets=[], subgroup_field=None, compute_calibration=False
    )
    value = paired.whole_file_value(rows, metric)
    assert value is not None
    # Per-class F1 is rounded to 6 places before the macro average in the scorer.
    assert value == pytest.approx(float(results[metric]), abs=1e-5)


# --- Matching the samples ----------------------------------------------------


def test_rows_without_an_id_or_with_a_repeated_id_cannot_be_matched() -> None:
    assert paired.index_rows([{"id": 1}, {"y_true": "a"}]) is None
    assert paired.index_rows([{"id": 1}, {"id": "1"}]) is None
    assert paired.index_rows([{"id": 0}, {"id": 1}]) == {"0": {"id": 0}, "1": {"id": 1}}


def test_different_samples_give_no_paired_result() -> None:
    rows = _llm_rows(seed=4)
    result = paired.paired_difference(_indexed(rows), _indexed(rows[:-1]), "exact_match")
    assert result == {"available": False, "reason": paired.DIFFERENT_SAMPLES}


def test_a_missing_value_on_one_side_gives_no_paired_result() -> None:
    """Comparing only the shared rows would compare something else than the two numbers."""
    rows = _llm_rows(seed=5)
    other = [dict(row) for row in rows]
    other[3]["judge_score"] = None
    result = paired.paired_difference(_indexed(rows), _indexed(other), "judge_score")
    assert result["reason"] == paired.MISSING_VALUES


def test_metrics_without_per_sample_rows_are_named_unsupported() -> None:
    rows = _indexed(_llm_rows(seed=6))
    for metric in ("rouge_l", "wer_normalized", "roc_auc", "ndcg@10"):
        assert paired.paired_difference(rows, rows, metric)["reason"] == paired.UNSUPPORTED_METRIC


def test_a_load_failure_reason_is_passed_through() -> None:
    rows = _indexed(_llm_rows(seed=7))
    result = paired.paired_difference(paired.PREDICTIONS_UNAVAILABLE, rows, "exact_match")
    assert result["reason"] == paired.PREDICTIONS_UNAVAILABLE


# --- The interval -------------------------------------------------------------


def _correct_rows(correct: set[int], n: int) -> dict[str, dict[str, Any]]:
    return {
        str(i): {"id": i, "y_true": "a", "y_pred": "a" if i in correct else "b"} for i in range(n)
    }


def test_a_real_gap_hidden_by_overlapping_intervals_is_found() -> None:
    """400 shared questions: the candidate solves every question the baseline solves, and 20 more.

    The two Wilson intervals overlap, so the old rule said "cannot be told apart".
    The per-sample difference is never negative; its interval excludes zero.
    """
    n = 400
    baseline = _correct_rows(set(range(280)), n)
    candidate = _correct_rows(set(range(300)), n)
    left = list(unc.wilson_interval(280, n))
    right = list(unc.wilson_interval(300, n))
    assert cmp.intervals_overlap(left, right) is True

    result = paired.paired_difference(baseline, candidate, "accuracy")
    assert result["available"] is True
    assert result["difference"] == pytest.approx(0.05)
    assert result["pairs"] == n
    assert result["ci"][0] > 0
    assert result["distinguishable"] is True


def test_identical_predictions_are_not_told_apart() -> None:
    rows = _indexed(_llm_rows(seed=8))
    result = paired.paired_difference(rows, rows, "exact_match_normalized")
    assert result["difference"] == 0
    assert result["ci"] == [0.0, 0.0]
    assert result["distinguishable"] is False


def test_the_same_files_give_the_same_interval_every_time() -> None:
    base = _indexed(_classification_rows(seed=9))
    cand = _indexed(_classification_rows(seed=10))
    first = paired.paired_difference(base, cand, "f1_macro", resamples=250)
    second = paired.paired_difference(base, cand, "f1_macro", resamples=250)
    assert first == second
    assert first["resamples"] == 250


def test_row_order_in_the_file_does_not_matter() -> None:
    rows = _llm_rows(seed=11)
    other = _llm_rows(seed=12)
    forward = paired.paired_difference(_indexed(rows), _indexed(other), "eval_loss")
    backward = paired.paired_difference(
        _indexed(list(reversed(rows))), _indexed(other), "eval_loss"
    )
    assert forward == backward


def test_perplexity_interval_is_finite_and_ordered() -> None:
    result = paired.paired_difference(
        _indexed(_llm_rows(seed=13)), _indexed(_llm_rows(seed=14)), "perplexity"
    )
    assert result["available"] is True
    low, high = result["ci"]
    assert math.isfinite(low) and math.isfinite(high) and low <= high


# --- The verdict ----------------------------------------------------------------


def _evidence(metric: str, value: float, ci: list[float], suite: str = "sv1") -> dict[str, Any]:
    line = {"value": value, "ci": ci, "sample_count": 400, "suite_version": suite}
    return {"evidence": {"lines": {metric: {**line, "split_hash": "s1"}}}}


def test_the_paired_result_decides_when_it_exists() -> None:
    paired_result = {
        "available": True,
        "method": paired.METHOD_PAIRED,
        "difference": 0.05,
        "ci": [0.03, 0.07],
        "pairs": 400,
        "distinguishable": True,
    }
    verdict = cmp.compare_metric(
        _evidence("accuracy", 0.70, [0.653, 0.743]),
        _evidence("accuracy", 0.75, [0.705, 0.791]),
        "accuracy",
        paired_result=paired_result,
    )
    assert verdict["verdict"] == cmp.DISTINGUISHABLE
    assert verdict["candidate_better"] is True
    assert verdict["method"] == paired.METHOD_PAIRED
    assert verdict["difference_ci"] == [0.03, 0.07]
    # The overlap is still reported, it just does not decide.
    assert verdict["intervals_overlap"] is True


def test_a_paired_interval_holding_zero_names_no_winner() -> None:
    paired_result = {
        "available": True,
        "difference": 0.01,
        "ci": [-0.01, 0.03],
        "pairs": 400,
        "distinguishable": False,
    }
    verdict = cmp.compare_metric(
        _evidence("accuracy", 0.60, [0.55, 0.65]),
        _evidence("accuracy", 0.90, [0.85, 0.95]),
        "accuracy",
        paired_result=paired_result,
    )
    assert verdict["verdict"] == cmp.INDISTINGUISHABLE
    assert "candidate_better" not in verdict


def test_lower_is_better_uses_the_sign_of_the_paired_difference() -> None:
    paired_result = {
        "available": True,
        "difference": -0.2,
        "ci": [-0.3, -0.1],
        "pairs": 400,
        "distinguishable": True,
    }
    verdict = cmp.compare_metric(
        _evidence("eval_loss", 1.2, [1.1, 1.3]),
        _evidence("eval_loss", 1.0, [0.9, 1.15]),
        "eval_loss",
        paired_result=paired_result,
    )
    assert verdict["candidate_better"] is True


def test_without_a_paired_result_the_overlap_rule_stays_and_says_why() -> None:
    verdict = cmp.compare_metric(
        _evidence("rouge_l", 0.40, [0.35, 0.45]),
        _evidence("rouge_l", 0.42, [0.37, 0.47]),
        "rouge_l",
        paired_result=paired.unavailable(paired.UNSUPPORTED_METRIC),
    )
    assert verdict["verdict"] == cmp.INDISTINGUISHABLE
    assert verdict["method"] == paired.METHOD_OVERLAP
    assert verdict["paired_unavailable"] == paired.UNSUPPORTED_METRIC


def test_different_suites_stay_not_comparable_whatever_the_paired_result() -> None:
    verdict = cmp.compare_metric(
        _evidence("accuracy", 0.70, [0.65, 0.75], suite="sv1"),
        _evidence("accuracy", 0.75, [0.70, 0.80], suite="sv2"),
        "accuracy",
        paired_result={
            "available": True,
            "difference": 0.05,
            "ci": [0.03, 0.07],
            "pairs": 9,
            "distinguishable": True,
        },
    )
    assert verdict["verdict"] == cmp.NOT_COMPARABLE


# --- The promote gate -------------------------------------------------------------


def _gate_results(value: float, ci: list[float]) -> dict[str, Any]:
    return {
        "accuracy": value,
        "confidence": {
            "sample_count": 400,
            "minimum_detectable_difference": 0.08,
            "intervals": {"accuracy": ci},
        },
    }


def test_the_gate_reads_noise_from_the_paired_result() -> None:
    """Below the (unpaired) detectable difference and overlapping, yet a real gap."""
    from app.services import registry

    significance = registry._significance(
        _gate_results(0.75, [0.705, 0.791]),
        _gate_results(0.70, [0.653, 0.743]),
        "accuracy",
        paired_result={
            "available": True,
            "method": paired.METHOD_PAIRED,
            "difference": 0.05,
            "ci": [0.03, 0.07],
            "pairs": 400,
            "level": 0.95,
            "distinguishable": True,
        },
    )
    assert significance["intervals_overlap"] is True
    assert significance["below_detectable"] is True
    assert significance["paired"]["ci"] == [0.03, 0.07]
    assert significance["noise"] is False


def test_the_gate_keeps_the_old_signals_without_a_paired_result() -> None:
    from app.services import registry

    significance = registry._significance(
        _gate_results(0.75, [0.705, 0.791]),
        _gate_results(0.70, [0.653, 0.743]),
        "accuracy",
        paired_result=paired.unavailable(paired.NO_SAMPLE_IDS),
    )
    assert "paired" not in significance
    assert significance["paired_unavailable"] == paired.NO_SAMPLE_IDS
    assert significance["noise"] is True


# --- End to end: prediction files in object storage --------------------------------


@requires_docker
@pytest.mark.integration
async def test_gate_and_comparison_read_the_prediction_files(seeded: dict[str, Any]) -> None:
    """400 gold examples; the candidate solves the incumbent's 280 and 20 more.

    The Wilson intervals overlap and the gap is below the (unpaired) detectable
    difference, so the old signals called it noise. The gate and the comparison
    screen both read the two prediction files from storage and find the gap.
    """
    import json

    from app.core.config import settings
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion
    from app.models.evaluation import EvaluationRun, EvaluationSuite
    from app.models.identity import Project
    from app.models.model import FineTunedModel, ModelVersion
    from app.models.training import TrainingJob, TrainingRun
    from app.services import registry, storage
    from app.services.evaluation import predictions_key
    from sqlalchemy import select

    n = 400
    suite_version = "sv-paired-e2e"

    async with session_scope() as session:
        org_id = (await session.execute(select(Project.org_id).limit(1))).scalar_one()
        suffix = uuid.uuid4().hex[:6]
        project = Project(org_id=org_id, name=f"paired-{suffix}", slug=f"paired-{suffix}")
        session.add(project)
        await session.flush()
        dataset = Dataset(
            project_id=project.id,
            name="altin",
            modality="text",
            task_type="text-classification",
            dataset_format="text-classification",
            classification="internal",
        )
        session.add(dataset)
        await session.flush()
        dataset_version = DatasetVersion(
            dataset_id=dataset.id,
            version_no=1,
            status="ready",
            row_count=n,
            content_hash="c-paired",
            split_hash="s-paired",
        )
        session.add(dataset_version)
        await session.flush()
        suite = EvaluationSuite(
            project_id=project.id,
            name="altin set",
            modality="text",
            task_type="text-classification",
            dataset_version_id=dataset_version.id,
            metric_config_json={"primary_metric": "accuracy"},
            is_gold=True,
        )
        model = FineTunedModel(
            project_id=project.id, name="sinif", task_type="text-classification", modality="text"
        )
        session.add_all([suite, model])
        await session.flush()

        async def version(no: int, status: str, correct: int) -> tuple[TrainingJob, ModelVersion]:
            job = TrainingJob(
                project_id=project.id,
                name=f"kosu-{no}",
                template_key="text-classification",
                dataset_version_id=dataset_version.id,
                status="succeeded",
            )
            session.add(job)
            await session.flush()
            run = TrainingRun(job_id=job.id, project_id=project.id)
            session.add(run)
            await session.flush()
            model_version = ModelVersion(
                fine_tuned_model_id=model.id,
                version_no=no,
                status=status,
                source_run_id=run.id,
                is_mock=False,
            )
            session.add(model_version)
            await session.flush()
            accuracy = correct / n
            ci = list(unc.wilson_interval(correct, n))
            evaluation = EvaluationRun(
                suite_id=suite.id,
                project_id=project.id,
                model_version_id=model_version.id,
                status="completed",
                results_json={
                    "accuracy": accuracy,
                    "confidence": {
                        "sample_count": n,
                        "minimum_detectable_difference": unc.minimum_detectable_difference(n),
                        "intervals": {"accuracy": ci},
                    },
                    "evidence": {
                        "context": {"suite_version": suite_version},
                        "lines": {
                            "accuracy": {
                                "value": accuracy,
                                "ci": ci,
                                "sample_count": n,
                                "suite_version": suite_version,
                                "split_hash": "s-paired",
                            }
                        },
                    },
                },
                finished_at=utcnow(),
            )
            session.add(evaluation)
            await session.flush()
            rows = _correct_rows(set(range(correct)), n)
            payload = "\n".join(json.dumps(row) for row in rows.values()).encode("utf-8")
            await storage.put_bytes(
                settings.s3_bucket_artifacts, predictions_key(evaluation.id), payload
            )
            return job, model_version

        incumbent_job, _ = await version(1, "promoted", correct=280)
        candidate_job, candidate = await version(2, "validated", correct=300)

        gate = await registry._evaluate_gold_gate(session, candidate)
        significance = gate.comparison["significance"]
        assert significance["intervals_overlap"] is True
        assert significance["below_detectable"] is True
        assert significance["paired"]["pairs"] == n
        assert significance["paired"]["ci"][0] > 0
        assert significance["noise"] is False
        assert gate.allowed is True
        assert [part["code"] for part in gate.reason_parts] == ["better"]

        built = await cmp.build(
            session, [incumbent_job.id, candidate_job.id], baseline_job_id=incumbent_job.id
        )
        (accuracy_row,) = [m for m in built["metrics"] if m["metric"] == "accuracy"]
        cell = next(c for c in accuracy_row["cells"] if c["job_id"] == str(candidate_job.id))
        assert cell["verdict"] == cmp.DISTINGUISHABLE
        assert cell["candidate_better"] is True
        assert cell["method"] == paired.METHOD_PAIRED
        assert cell["pairs"] == n
        assert cell["difference_ci"][0] > 0
