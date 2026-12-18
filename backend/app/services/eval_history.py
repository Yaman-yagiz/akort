"""Evaluation history: trend (E) and per-example diff (F).

The platform could compare two evaluations but could not answer two
questions:

  1. "How did this suite do over the last ten versions?" A single number is
     not a curve; a regression only shows when you look in order.
  2. "Which EXAMPLES got worse?" A drop in the total score does not say
     what happened. Half of them can improve and half get worse while the
     average stays the same, and that is a completely different situation.

Both are produced from existing data: the trend from the `evaluation_runs`
table, the diff from the `predictions.jsonl` files in MinIO. No new measurement.
"""

from __future__ import annotations

import itertools
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ValidationError
from app.models.enums import EvaluationStatus, TaskType
from app.models.evaluation import EvaluationRun, EvaluationSuite
from app.models.model import FineTunedModel, ModelVersion
from app.services import evaluation as eval_service
from app.services import metrics_compute as mc
from app.services import registry

# For continuous metrics (loss, WER) two numbers are almost never exactly
# equal. A difference below this threshold counts as "unchanged". This is
# NOT A STATISTICAL TEST, it is a display threshold and is written to the report.
DEFAULT_MIN_DELTA = 0.01

# Number of examples carried in the buckets. Carrying all of them makes the
# response hundreds of KB, and the UI does not show beyond the first page anyway.
DEFAULT_TOP_N = 50


# --------------------------------------------------------------------------
# E - Trend
# --------------------------------------------------------------------------


async def suite_trend(
    session: AsyncSession,
    *,
    suite_id: uuid.UUID,
    metric: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """A suite's score across versions, OLDEST TO NEWEST.

    Each point carries a confidence interval and the difference from the
    previous point. If the difference is smaller than the measurement
    uncertainty it is marked as "noise" - a line going up and down in the trend
    chart gives the impression of a real change but is often the same model.
    """
    suite = await eval_service.get_suite(session, suite_id)
    # The last `limit` evaluations are taken, then reversed to oldest-to-newest.
    # Previously they were sorted oldest to newest and then cut: for a suite with
    # more evaluations than the limit, the trend showed the OLDEST points and
    # `latest` was not the real last evaluation.
    rows = list(
        reversed(
            (
                await session.execute(
                    select(EvaluationRun)
                    .where(
                        EvaluationRun.suite_id == suite_id,
                        EvaluationRun.status == str(EvaluationStatus.COMPLETED),
                    )
                    .order_by(
                        EvaluationRun.finished_at.desc().nulls_last(), EvaluationRun.id.desc()
                    )
                    .limit(limit)
                )
            )
            .scalars()
            .all()
        )
    )

    # An evaluation derived from a mock version measures a model that was NOT
    # REALLY trained. Putting it on the same curve as real measurements makes the
    # line not unreadable but WRONG. It is left out - but not silently: its count
    # is written to the response.
    excluded_mock = sum(1 for run in rows if run.is_mock)
    rows = [run for run in rows if not run.is_mock]

    primary = str(
        metric
        or (suite.metric_config_json or {}).get("primary_metric")
        or (registry.guess_primary_metric(rows[-1].results_json or {}) if rows else "eval_loss")
    )

    points: list[dict[str, Any]] = []
    for run in rows:
        results = run.results_json or {}
        value = registry.metric_value(results, primary)
        if value is None:
            continue
        confidence = results.get("confidence") or {}
        interval = (confidence.get("intervals") or {}).get(primary)
        points.append(
            {
                "eval_run_id": str(run.id),
                "finished_at": run.finished_at.isoformat() if run.finished_at else None,
                "model_version_id": str(run.model_version_id) if run.model_version_id else None,
                "model_name": None,
                "version_no": None,
                "value": round(value, 6),
                "interval": list(interval) if isinstance(interval, list) else None,
                "sample_count": confidence.get("sample_count"),
                "underpowered": bool(confidence.get("underpowered")),
                "minimum_detectable_difference": confidence.get("minimum_detectable_difference"),
                "is_mock": run.is_mock,
            }
        )

    await _attach_version_labels(session, points)
    annotate_trend(points, primary)

    values = [p["value"] for p in points]
    lower_is_better = is_lower_better(primary)
    return {
        "suite_id": str(suite_id),
        "suite_name": suite.name,
        "task_type": suite.task_type,
        "metric": primary,
        "lower_is_better": lower_is_better,
        "points": points,
        "best": (min(values) if lower_is_better else max(values)) if values else None,
        "latest": values[-1] if values else None,
        "excluded_mock": excluded_mock,
    }


def is_lower_better(metric: str) -> bool:
    from app.services.metric_semantics import lower_is_better

    return lower_is_better(metric)


def annotate_trend(points: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Writes the difference between consecutive points and whether it is REAL.

    The direction depends on the metric: for loss a drop is good, for accuracy a
    rise. Also, if the difference is smaller than the smallest difference that
    gold set can distinguish, `noise` is set - a line going up and down in the
    chart gives the impression of a real change but is often the same model.
    """
    for previous, current in itertools.pairwise(points):
        delta = round(current["value"] - previous["value"], 6)
        detectable = current.get("minimum_detectable_difference") or previous.get(
            "minimum_detectable_difference"
        )
        current["delta"] = delta
        current["improved"] = registry.is_better(metric, current["value"], previous["value"])
        current["noise"] = (
            abs(delta) < float(detectable) if isinstance(detectable, int | float) else None
        )
    return points


async def _attach_version_labels(session: AsyncSession, points: list[dict[str, Any]]) -> None:
    """Adds the model name and version number to the points.

    In the chart the x axis must be the VERSION, not the date; the user says
    "it broke in v3", not "it broke on 14 September".
    """
    ids = {uuid.UUID(p["model_version_id"]) for p in points if p["model_version_id"]}
    if not ids:
        return
    rows = (
        await session.execute(
            select(ModelVersion.id, ModelVersion.version_no, FineTunedModel.name)
            .join(FineTunedModel, FineTunedModel.id == ModelVersion.fine_tuned_model_id)
            .where(ModelVersion.id.in_(ids))
        )
    ).all()
    labels = {str(vid): (no, name) for vid, no, name in rows}
    for point in points:
        label = labels.get(point["model_version_id"] or "")
        if label:
            point["version_no"], point["model_name"] = label


# --------------------------------------------------------------------------
# F - Per-example diff
# --------------------------------------------------------------------------


def _example_score(prediction: dict[str, Any], task_type: str) -> float | None:
    """The score of a single example.

    1/0 (correct/wrong) in classification; that example's normalized WER in
    ASR; loss in generative tasks. HIGHER is not always better; the task's own
    direction applies - the direction is returned separately.
    """
    if task_type in (str(TaskType.TEXT_CLASSIFICATION), str(TaskType.AUDIO_CLASSIFICATION)):
        if prediction.get("y_true") is None or prediction.get("y_pred") is None:
            return None
        return 1.0 if str(prediction["y_true"]) == str(prediction["y_pred"]) else 0.0
    if task_type == str(TaskType.ASR):
        reference, hypothesis = prediction.get("y_true"), prediction.get("y_pred")
        if reference is None or hypothesis is None:
            return None
        return mc.word_error_rate(
            [mc.normalize_turkish(str(reference))], [mc.normalize_turkish(str(hypothesis))]
        )
    loss = prediction.get("loss")
    return float(loss) if isinstance(loss, int | float) else None


def _binary_task(task_type: str) -> bool:
    return task_type in (
        str(TaskType.TEXT_CLASSIFICATION),
        str(TaskType.AUDIO_CLASSIFICATION),
    )


def _index(predictions: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], str]:
    """Indexes predictions by `id`; falls back to order if missing.

    Falling back to order is valid because both runs process the SAME gold set
    in the same order - but this is an assumption and is written to the response.
    """
    if all(p.get("id") is not None for p in predictions) and predictions:
        keyed = {str(p["id"]): p for p in predictions}
        if len(keyed) == len(predictions):
            return keyed, "id"
    return {str(i): p for i, p in enumerate(predictions)}, "index"


def compare_predictions(
    base_predictions: list[dict[str, Any]],
    candidate_predictions: list[dict[str, Any]],
    *,
    task_type: str,
    top_n: int = DEFAULT_TOP_N,
    min_delta: float = DEFAULT_MIN_DELTA,
) -> dict[str, Any]:
    """Per-example comparison of two prediction lists.

    Pure function: knows nothing about the database or storage, so it can be
    tested directly. Loading and permission checks are in `prediction_diff`.
    """
    base_index, base_key = _index(base_predictions)
    candidate_index, candidate_key = _index(candidate_predictions)
    matched_by = "id" if base_key == candidate_key == "id" else "index"

    binary = _binary_task(task_type)
    # In classification the score is 1/0 and HIGHER is better; for loss and WER lower.
    lower_is_better = not binary

    regressed: list[dict[str, Any]] = []
    improved: list[dict[str, Any]] = []
    unchanged = both_wrong = both_right = 0
    compared = 0

    for key in base_index.keys() & candidate_index.keys():
        left, right = base_index[key], candidate_index[key]
        base_score = _example_score(left, task_type)
        candidate_score = _example_score(right, task_type)
        if base_score is None or candidate_score is None:
            continue
        compared += 1
        delta = candidate_score - base_score
        record = {
            "id": key,
            "text": str(right.get("text") or left.get("text") or "")[:400],
            "y_true": str(right.get("y_true", ""))[:400],
            "base_pred": str(left.get("y_pred", ""))[:400],
            "candidate_pred": str(right.get("y_pred", ""))[:400],
            "base_score": round(base_score, 6),
            "candidate_score": round(candidate_score, 6),
            "delta": round(delta, 6),
        }
        if binary:
            if base_score == candidate_score:
                if base_score == 1.0:
                    both_right += 1
                else:
                    both_wrong += 1
            elif candidate_score < base_score:
                regressed.append(record)
            else:
                improved.append(record)
            continue

        worse = delta > 0 if lower_is_better else delta < 0
        if abs(delta) < min_delta:
            unchanged += 1
        elif worse:
            regressed.append(record)
        else:
            improved.append(record)

    regressed.sort(key=lambda r: -abs(r["delta"]))
    improved.sort(key=lambda r: -abs(r["delta"]))

    return {
        "task_type": task_type,
        "matched_by": matched_by,
        "lower_is_better": lower_is_better,
        "min_delta": None if binary else min_delta,
        "counts": {
            "base_total": len(base_predictions),
            "candidate_total": len(candidate_predictions),
            "compared": compared,
            "unmatched": len(base_index.keys() ^ candidate_index.keys()),
            "regressed": len(regressed),
            "improved": len(improved),
            "unchanged": unchanged,
            "both_correct": both_right if binary else None,
            "both_wrong": both_wrong if binary else None,
        },
        # This is the real finding: if there is movement in both directions while
        # the average stays the same, the model HAS CHANGED, just evenly.
        "churn": len(regressed) + len(improved),
        "regressed": regressed[:top_n],
        "improved": improved[:top_n],
    }


async def prediction_diff(
    session: AsyncSession,
    *,
    base_run_id: uuid.UUID,
    candidate_run_id: uuid.UUID,
    top_n: int = DEFAULT_TOP_N,
    min_delta: float = DEFAULT_MIN_DELTA,
) -> dict[str, Any]:
    """The PER-EXAMPLE difference between two evaluations.

    Half of the examples can improve and half get worse while the total score
    stays the same; the average hides this. Here each example is matched one by one.
    """
    base = await eval_service.get_run(session, base_run_id)
    candidate = await eval_service.get_run(session, candidate_run_id)
    if base.id == candidate.id:
        raise ValidationError(
            "Bir degerlendirme kendisiyle karsilastirilamaz.", code="same_evaluation"
        )
    if base.suite_id != candidate.suite_id:
        # Different suite = different gold set. Example ids do not overlap, and
        # even if they do, it is NOT the same example.
        raise ValidationError(
            "Iki degerlendirme ayni gold set uzerinde kosmamis; ornekler eslenemez.",
            code="suite_mismatch",
        )
    for run in (base, candidate):
        if run.status != str(EvaluationStatus.COMPLETED):
            raise ValidationError(
                "Yalnizca tamamlanmis degerlendirmeler karsilastirilabilir.",
                code="evaluation_not_completed",
            )

    suite: EvaluationSuite = await eval_service.get_suite(session, base.suite_id)
    diff = compare_predictions(
        await eval_service.load_predictions(base.id),
        await eval_service.load_predictions(candidate.id),
        task_type=suite.task_type,
        top_n=top_n,
        min_delta=min_delta,
    )
    return {
        "base_run_id": str(base.id),
        "candidate_run_id": str(candidate.id),
        "suite_id": str(suite.id),
        "suite_name": suite.name,
        **diff,
    }
