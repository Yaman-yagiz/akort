"""Evaluation: scoring, baseline comparison, error analysis (Section 12)."""

from __future__ import annotations

import json
import random
import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.enums import EvaluationStatus, ProjectDomain, TaskType
from app.models.evaluation import EvaluationMetric, EvaluationRun, EvaluationSuite
from app.models.identity import Project
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Checkpoint
from app.services import dataset_facts, judge, nodes, storage
from app.services import evidence as ev
from app.services import metrics_compute as mc
from app.services import uncertainty as unc
from app.services.dataset_validation import split_jsonl_lines

log = get_logger(__name__)


async def get_suite(session: AsyncSession, suite_id: uuid.UUID) -> EvaluationSuite:
    suite = (
        await session.execute(select(EvaluationSuite).where(EvaluationSuite.id == suite_id))
    ).scalar_one_or_none()
    if suite is None:
        raise NotFoundError("Evaluation suite not found.")
    return suite


async def get_run(session: AsyncSession, run_id: uuid.UUID) -> EvaluationRun:
    run = (
        await session.execute(select(EvaluationRun).where(EvaluationRun.id == run_id))
    ).scalar_one_or_none()
    if run is None:
        raise NotFoundError("Evaluation run not found.")
    return run


# Finished run: cannot be cancelled, is not rescored.
TERMINAL_STATUSES = frozenset(
    {
        str(EvaluationStatus.COMPLETED),
        str(EvaluationStatus.FAILED),
        str(EvaluationStatus.CANCELLED),
    }
)


def request_cancel(run: EvaluationRun) -> bool:
    """Records the cancel request; closes a queued run immediately.

    A running run is closed by the executor: it sees the request, stops the
    container and deletes the partial predictions (`workers/evaluation_runner.py`).
    Returns whether the run was running. Previously there was no cancel path: the
    test measurement of an ASR model stuck in a loop held the GPU lane for 4 h 9 min
    (live, 2026-10-09).
    """
    if run.status in TERMINAL_STATUSES:
        raise ConflictError("The evaluation has already finished.", code="evaluation_terminal")
    run.cancel_requested_at = utcnow()
    if run.status != str(EvaluationStatus.QUEUED):
        return True
    mark_cancelled(run)
    return False


def mark_cancelled(run: EvaluationRun) -> None:
    run.status = str(EvaluationStatus.CANCELLED)
    run.error_message = "The evaluation was cancelled by the user."
    run.finished_at = utcnow()


def predictions_key(eval_run_id: uuid.UUID) -> str:
    return f"evaluations/{eval_run_id}/predictions.jsonl"


def judge_metadata_key(eval_run_id: uuid.UUID) -> str:
    return f"evaluations/{eval_run_id}/judge.json"


# Fields belonging to the judge's IDENTITY. The container writes them, the backend
# reads them back. The scores themselves are NOT here: the backend recomputes them
# from the predictions with `score_judge`, and the container's number does not
# override it.
JUDGE_IDENTITY_FIELDS = (
    "model_ref",
    "fingerprint",
    "scale",
    "criteria",
    "reference_probe_count",
    "reference_mean",
)

# RAW OBSERVATIONS written by the container. They are kept apart from the identity
# because they do not claim anything, they RECORD something: the backend computes
# the rates (`judge.summarize_position_probe`). The reason for the split is the same
# as for the identity fields - if the container wrote a rate, how that rate was
# produced could not be checked and it could silently change between container
# versions.
JUDGE_OBSERVATION_FIELDS = ("position_probe",)


async def load_judge_metadata(eval_run_id: uuid.UUID) -> dict[str, Any] | None:
    """The judge's identity: which model, which rubric, which fingerprint.

    This block was written to the object store as `judge.json` and NOTHING read it
    back. The result: a score showed up in the UI but nobody knew what produced
    it.

    The fingerprint exists exactly for this: if the model, rubric, scale or prompt
    changed, the scores CANNOT BE COMPARED with earlier ones. A fingerprint that is
    not shown is close to a fingerprint that was never computed.
    """
    try:
        content = await storage.get_bytes(
            settings.s3_bucket_artifacts, judge_metadata_key(eval_run_id)
        )
    except Exception:
        # With the judge off the file is never created; this is not an error.
        return None
    try:
        payload = json.loads(content.decode("utf-8"))
    except Exception:
        log.warning("evaluation.judge_metadata_unreadable", eval_run_id=str(eval_run_id))
        return None
    if not isinstance(payload, dict):
        return None
    return {
        key: payload[key]
        for key in (*JUDGE_IDENTITY_FIELDS, *JUDGE_OBSERVATION_FIELDS)
        if key in payload
    }


async def load_predictions(eval_run_id: uuid.UUID) -> list[dict[str, Any]]:
    content = await storage.get_bytes(settings.s3_bucket_artifacts, predictions_key(eval_run_id))
    return [json.loads(line) for line in split_jsonl_lines(content.decode("utf-8")) if line.strip()]


def _merge_intervals(
    results: dict[str, Any],
    intervals: dict[str, tuple[float, float] | None],
    methods: dict[str, str],
    *,
    sample_count: int | None = None,
) -> None:
    """Adds intervals computed later to the existing `confidence` block.

    Some metrics are conditional: ROC/PR area is computed only for binary
    classification, calibration only when requested. They are added to the block
    where they are computed; otherwise the block would be built once and never
    touched again, and these metrics would stay WITHOUT INTERVALS - the evidence
    row would mark them as "missing evidence".

    Intervals collapsed to a single point are repaired or flagged here too with
    `unc.repair_degenerate`; so the same rule is not forgotten in a second place
    for intervals that do not go through `summarize`.
    """
    block = results.get("confidence")
    if not isinstance(block, dict):
        return
    count = sample_count if sample_count is not None else int(block.get("sample_count") or 0)
    repaired, overrides, degenerate = unc.repair_degenerate(
        intervals, sample_count=count, level=float(block.get("level") or unc.DEFAULT_LEVEL)
    )
    for key, interval in repaired.items():
        if interval is None:
            continue
        block.setdefault("intervals", {})[key] = list(interval)
        block.setdefault("methods", {})[key] = overrides.get(key) or methods.get(
            key, block.get("method", "bootstrap")
        )
        if key in degenerate:
            block.setdefault("degenerate_intervals", {})[key] = degenerate[key]


# POSITIVE class selection for binary (probability-based) metrics.
#
# The positive class used to be `sorted(labels)[-1]`: the alphabetically last label.
# In an `attack/benign` set the positive became "benign", in an `anomaly/normal`
# set "normal"; FPR@TPR and alert volume were computed for NORMAL traffic, not for
# attacks. The score was the probability of the model's last class; when only two
# classes appeared in the set of a multi-class model, the ROC was computed with
# another class's score. Now the selection is an explicit order and the report
# says WHICH class is positive and WHY it was chosen:
#   1. configuration: `metric_config.positive_label` / `negative_labels`,
#   2. label meaning: "benign", "normal", "healthy"... are negative;
#      "attack", "anomaly", "fraud"... are positive,
#   3. the model's positive class (the last class in a binary model, the LABEL_1 rule),
#   4. the minority class.
# The score is always the SUM OF THE PROBABILITIES of the positive class(es), and
# which probability belongs to which class is read from the predictions file.
NEGATIVE_LABEL_HINTS = frozenset(
    {
        "benign",
        "normal",
        "negative",
        "neg",
        "clean",
        "legit",
        "legitimate",
        "ham",
        "safe",
        "healthy",
        "none",
        "no",
        "false",
        "0",
        "iyi_huylu",
        "temiz",
        "saglikli",
        "olumsuz",
        "negatif",
        "yok",
        "hayir",
        "guvenli",
        "zararsiz",
        "normal_trafik",
    }
)
# Subset of the negatives: only names that describe the ABSENCE OF AN EVENT. In a
# multi-class set the "event / no event" grouping is done only with these.
ABSENCE_LABEL_HINTS = frozenset(
    {
        "benign",
        "normal",
        "clean",
        "legit",
        "legitimate",
        "ham",
        "safe",
        "healthy",
        "none",
        "iyi_huylu",
        "temiz",
        "saglikli",
        "guvenli",
        "zararsiz",
        "normal_trafik",
    }
)
POSITIVE_LABEL_HINTS = frozenset(
    {
        "attack",
        "malicious",
        "malware",
        "anomaly",
        "anomalous",
        "fraud",
        "spam",
        "phishing",
        "intrusion",
        "positive",
        "pos",
        "true",
        "yes",
        "1",
        "malignant",
        "disease",
        "abnormal",
        "saldiri",
        "zararli",
        "anomali",
        "dolandiricilik",
        "pozitif",
        "olumlu",
        "evet",
        "var",
        "hastalikli",
        "kotu_huylu",
    }
)

_LABEL_FOLD = str.maketrans("İIıĞğÜüŞşÖöÇç", "iiigguussoocc")

# Curves are stored with at most this many points. Previously the first 500 points
# were CUT OFF: in sets with more than 500 thresholds the curve ended in the middle
# of the axis and the user could take that for the model's behaviour.
CURVE_MAX_POINTS = 500


def _label_key(label: str) -> str:
    folded = label.translate(_LABEL_FOLD).lower().strip()
    return "_".join(folded.replace("-", " ").split())


def _downsample_indices(count: int, limit: int = CURVE_MAX_POINTS) -> list[int]:
    """Evenly spaced point selection; the first and last points are ALWAYS kept."""
    if count <= limit:
        return list(range(count))
    step = (count - 1) / (limit - 1)
    return sorted({round(i * step) for i in range(limit)})


def _probability_rows(
    predictions: list[dict[str, Any]],
) -> tuple[list[dict[str, float]] | None, str | None, list[str]]:
    """Per-row {label: probability} and where it comes from.

    1. `probabilities` + `probability_labels` (written by the runner): certain.
    2. Old rows carry only a `probabilities` list. The prediction is the label of
       the `argmax`; it is used if each index's label can be derived from the
       predictions CONSISTENTLY and COMPLETELY.
    3. `y_score` + `y_score_label`: only that class's probability is known.
    If none of these, None: which class the score belongs to is UNKNOWN and the
    binary metrics are not computed - guessing would produce the ROC of the wrong
    class.
    """
    rows: list[dict[str, float]] = []
    model_labels: list[str] = []
    for prediction in predictions:
        probs = prediction.get("probabilities")
        names = prediction.get("probability_labels")
        if not (isinstance(probs, list) and isinstance(names, list) and len(probs) == len(names)):
            break
        rows.append({str(n): float(v) for n, v in zip(names, probs, strict=True)})
        model_labels = [str(n) for n in names]
    else:
        if rows:
            return rows, "probability_labels", model_labels

    mapping: dict[int, str] = {}
    width: int | None = None
    consistent = bool(predictions)
    for prediction in predictions:
        probs = prediction.get("probabilities")
        if not isinstance(probs, list) or not probs:
            consistent = False
            break
        if width is None:
            width = len(probs)
        if len(probs) != width:
            consistent = False
            break
        index = max(range(len(probs)), key=lambda i: float(probs[i]))
        label = str(prediction.get("y_pred"))
        if mapping.setdefault(index, label) != label:
            consistent = False
            break
    if (
        consistent
        and width is not None
        and set(mapping) == set(range(width))
        and len(set(mapping.values())) == width
    ):
        names = [mapping[i] for i in range(width)]
        return (
            [{names[i]: float(v) for i, v in enumerate(p["probabilities"])} for p in predictions],
            "argmax_inferred",
            names,
        )

    if predictions and all(
        isinstance(p.get("y_score"), int | float) and p.get("y_score_label") is not None
        for p in predictions
    ):
        labels_seen = {str(p["y_score_label"]) for p in predictions}
        if len(labels_seen) == 1:
            label = labels_seen.pop()
            return [{label: float(p["y_score"])} for p in predictions], "y_score_label", []
    return None, None, []


def resolve_binary_task(
    predictions: list[dict[str, Any]],
    *,
    labels: list[str],
    positive_label: str | None,
    negative_labels: list[str] | None,
) -> dict[str, Any]:
    """For which classes and with which score the binary metrics are computed.

    Returns: if `applicable` is True, `positive_labels`, `negative_labels`,
    `source`, `reduction`, `score_source`, `y_true` (0/1) and `y_score`
    (positive probability); if False, `reason`.
    """
    prob_rows, score_source, model_labels = _probability_rows(predictions)
    space = sorted({*labels, *model_labels})

    def not_applicable(reason: str) -> dict[str, Any]:
        return {"applicable": False, "reason": reason}

    if len({str(p["y_true"]) for p in predictions}) < 2:
        return not_applicable(
            "The evaluation set has only one class; the ROC/PR curve is undefined."
        )

    positive: list[str]
    source: str
    if positive_label is not None:
        if str(positive_label) not in space:
            return not_applicable(
                f"The configured positive class '{positive_label}' is in neither the set's "
                f"nor the model's labels ({', '.join(space)})."
            )
        positive = [str(positive_label)]
        source = "config"
    elif negative_labels:
        wanted = {str(v) for v in negative_labels}
        positive = [label for label in space if label not in wanted]
        source = "config_negative_labels"
        if not positive or len(positive) == len(space):
            return not_applicable(
                "The negative_labels setting does not split the set's labels into two groups "
                f"(labels: {', '.join(space)})."
            )
    elif len(labels) == 2:
        negatives = [label for label in labels if _label_key(label) in NEGATIVE_LABEL_HINTS]
        positives = [label for label in labels if _label_key(label) in POSITIVE_LABEL_HINTS]
        last = model_labels[-1] if model_labels else None
        if len(negatives) == 1:
            positive = [label for label in labels if label != negatives[0]]
            source = "label_semantics"
        elif len(positives) == 1:
            positive = positives
            source = "label_semantics"
        elif last in labels and len(model_labels) == 2:
            positive = [str(last)]
            source = "model_positive_class"
        else:
            counts = Counter(str(p["y_true"]) for p in predictions)
            positive = [min(labels, key=lambda label: (counts.get(label, 0), label))]
            source = "minority_class"
    else:
        # In a multi-class set, grouping is done only if there is a class that
        # describes the "ABSENCE of an event" (benign, normal, healthy...): "is there
        # an attack". Generic names like "negative" are not used here - in sentiment
        # analysis "negative" is not the absence of an event but one of the classes.
        absence = [label for label in space if _label_key(label) in ABSENCE_LABEL_HINTS]
        if absence and len(absence) < len(space):
            positive = [label for label in space if label not in absence]
            source = "label_semantics"
        else:
            return not_applicable(
                f"In a multi-class set ({len(labels)} classes) there is no positive/negative "
                "split. For ROC-AUC, PR-AUC and FPR at a fixed TPR, set "
                "metric_config.positive_label (one-vs-rest) or metric_config.negative_labels "
                "(for example 'benign')."
            )

    negative = [label for label in space if label not in positive]
    y_true = [1 if str(p["y_true"]) in positive else 0 for p in predictions]
    if len(set(y_true)) < 2:
        return not_applicable(
            "The evaluation set does not have both positive and negative classes; "
            "the ROC/PR curve is undefined."
        )
    if prob_rows is None:
        return not_applicable(
            "The prediction file does not say which probability belongs to which class "
            "(no probability_labels); ROC/PR cannot be computed without the positive "
            "class's score."
        )
    if score_source == "y_score_label" and set(prob_rows[0]) != set(positive):
        return not_applicable(
            "The prediction file has the probability of only one class, and that class "
            "is not the positive class."
        )
    y_score = [sum(row.get(label, 0.0) for label in positive) for row in prob_rows]
    if len(labels) == 2 and len(positive) == 1:
        reduction = "binary"
    elif len(positive) == 1:
        reduction = "one_vs_rest"
    else:
        reduction = "grouped"
    return {
        "applicable": True,
        "positive_labels": positive,
        "negative_labels": negative,
        "source": source,
        "reduction": reduction,
        "score_source": score_source,
        "y_true": y_true,
        "y_score": y_score,
    }


BINARY_SOURCE_NOTES = {
    "config": "Positive class from the suite configuration (positive_label).",
    "config_negative_labels": "Negative classes from the suite configuration (negative_labels).",
    "label_semantics": (
        "Positive class chosen from the label names (e.g. benign/normal negative, "
        "attack/anomaly positive). If that is wrong, set metric_config.positive_label."
    ),
    "model_positive_class": (
        "The label names did not say which class is positive; the model's positive class "
        "(the last class of a two-class model) was used. If that is wrong, set "
        "metric_config.positive_label."
    ),
    "minority_class": (
        "The label names did not say which class is positive; the minority class of the "
        "set was counted as positive. If that is wrong, set metric_config.positive_label."
    ),
}


def score_classification(
    predictions: list[dict[str, Any]],
    *,
    domain: str,
    tpr_targets: list[float],
    subgroup_field: str | None,
    compute_calibration: bool,
    positive_label: str | None = None,
    negative_labels: list[str] | None = None,
) -> dict[str, Any]:
    y_true = [str(p["y_true"]) for p in predictions]
    y_pred = [str(p["y_pred"]) for p in predictions]
    labels = sorted({*y_true, *y_pred})

    results: dict[str, Any] = {
        **mc.f1_scores(y_true, y_pred, labels),
        "labels": labels,
        "confusion_matrix": mc.confusion_matrix(y_true, y_pred, labels),
        "per_class": mc.per_class_scores(y_true, y_pred, labels),
        "support": len(predictions),
    }

    # Uncertainty: a point estimate alone is misleading. `accuracy 0.882353` on
    # 51 examples carries +-0.089; six decimal places is a claim of precision that
    # was not measured.
    correct = sum(1 for a, p in zip(y_true, y_pred, strict=True) if a == p)
    wilson = unc.wilson_interval(correct, len(y_true))

    # The macro and weighted forms of F1 are NOT proportions; they are computed by
    # resampling. Both are computed on the SAME resamples: in separate calls they
    # would see different resamples and could not be interpreted together in the
    # same report.
    def _f1(sample: Sequence[Any]) -> dict[str, Any]:
        return mc.f1_scores(
            [str(p["y_true"]) for p in sample],
            [str(p["y_pred"]) for p in sample],
            labels,
        )

    # Micro F1 is the SAME number as accuracy when every prediction is in the label
    # set, and the same Wilson interval belongs to it. Otherwise (a prediction outside
    # the labels) it is a separate number and is computed with bootstrap.
    micro_is_accuracy = results["f1_micro"] == results["accuracy"]
    bootstrap_keys = ["f1_macro", "f1_weighted"] + ([] if micro_is_accuracy else ["f1_micro"])
    resampled = unc.bootstrap_vector(predictions, _f1, bootstrap_keys)
    intervals: dict[str, tuple[float, float] | None] = {
        # Accuracy is a PROPORTION: the closed-form formula is used, bootstrap is not needed.
        "accuracy": wilson,
        **({"f1_micro": wilson} if micro_is_accuracy else {}),
        **resampled,
    }
    methods = {
        "accuracy": "wilson",
        "f1_micro": "wilson" if micro_is_accuracy else "bootstrap",
        "f1_macro": "bootstrap",
        "f1_weighted": "bootstrap",
    }
    results["confidence"] = unc.summarize(
        sample_count=len(predictions),
        intervals=intervals,
        method="wilson+bootstrap",
        methods=methods,
    )

    counts = Counter(y_true)
    minority_ratio = min(counts.values()) / max(1, len(y_true)) if counts else 0.0
    results["class_balance"] = {
        "distribution": dict(counts),
        "minority_ratio": round(minority_ratio, 6),
        "imbalanced": minority_ratio < 0.05,
    }

    # Probability-based (binary) metrics: the positive class is chosen EXPLICITLY and
    # written to the report (see `resolve_binary_task`).
    task = resolve_binary_task(
        predictions,
        labels=labels,
        positive_label=positive_label,
        negative_labels=negative_labels,
    )
    public_task = {k: v for k, v in task.items() if k not in ("y_true", "y_score")}
    if task["applicable"]:
        public_task["note"] = BINARY_SOURCE_NOTES.get(task["source"], "")
        public_task["score"] = (
            "Sum of the model's probabilities for the positive class(es); threshold rule "
            "score >= threshold."
        )
    results["binary_task"] = public_task
    if task["applicable"]:
        binary_true = list(task["y_true"])
        binary_score = list(task["y_score"])
        # Example -> binary (truth, score) mapping; on resampling the prediction
        # record itself is carried, the score is read from this table.
        pair_by_row = {
            id(p): (truth, score)
            for p, truth, score in zip(predictions, binary_true, binary_score, strict=True)
        }
        curve = mc.roc_curve(binary_true, binary_score)
        results["positive_label"] = " + ".join(task["positive_labels"])
        results["pr_auc"] = round(mc.average_precision(binary_true, binary_score), 6)
        results["roc_auc"] = round(mc.auc(curve["fpr"], curve["tpr"]), 6)
        roc_index = _downsample_indices(len(curve["fpr"]))
        results["roc_curve"] = {
            "fpr": [round(curve["fpr"][i], 5) for i in roc_index],
            "tpr": [round(curve["tpr"][i], 5) for i in roc_index],
            "point_count": len(curve["fpr"]),
        }
        pr = mc.precision_recall_curve(binary_true, binary_score)
        pr_index = _downsample_indices(len(pr["precision"]))
        results["pr_curve"] = {
            "precision": [round(pr["precision"][i], 5) for i in pr_index],
            "recall": [round(pr["recall"][i], 5) for i in pr_index],
            "point_count": len(pr["precision"]),
        }
        operating_points = mc.fpr_at_tpr(binary_true, binary_score, tpr_targets)
        results["fpr_at_tpr"] = operating_points
        results["alarm_volume_per_1000"] = [
            {
                "target_tpr": point["target_tpr"],
                "threshold": point["threshold"],
                "positives_per_1000": mc.alarm_volume(binary_score, point["threshold"]),
            }
            for point in operating_points
        ]

        # Areas under the curve also come from the resample; if shown as points, an
        # AUC measured on 28 examples and an AUC measured on 2800 examples would be
        # presented with the same confidence.
        def _binary(sample: Any) -> tuple[list[int], list[float]]:
            pairs = [pair_by_row[id(p)] for p in sample]
            return [t for t, _ in pairs], [s for _, s in pairs]

        def _roc_auc(sample: Any) -> float | None:
            truth, score = _binary(sample)
            if len(set(truth)) < 2:
                # ROC is undefined on a single-class resample; no number is produced.
                return None
            curve = mc.roc_curve(truth, score)
            return mc.auc(curve["fpr"], curve["tpr"])

        def _pr_auc(sample: Any) -> float | None:
            truth, score = _binary(sample)
            if len(set(truth)) < 2:
                return None
            return mc.average_precision(truth, score)

        binary_intervals = unc.bootstrap_many(predictions, {"roc_auc": _roc_auc, "pr_auc": _pr_auc})
        _merge_intervals(results, binary_intervals, {"roc_auc": "bootstrap", "pr_auc": "bootstrap"})

        if compute_calibration or domain == str(ProjectDomain.HEALTH):
            results["brier_score"] = round(mc.brier_score(binary_true, binary_score), 6)
            # Brier is the MEAN of the per-example (probability - outcome)^2 values;
            # resampling is done on the scores.
            per_item_brier = [
                (score - truth) ** 2 for truth, score in zip(binary_true, binary_score, strict=True)
            ]
            ece_interval = unc.bootstrap_many(
                predictions,
                {
                    "expected_calibration_error": lambda sample: mc.expected_calibration_error(
                        *_binary(sample)
                    )
                },
            )
            _merge_intervals(
                results,
                {
                    "brier_score": unc.bootstrap_mean_ci(per_item_brier),
                    **ece_interval,
                },
                {"brier_score": "bootstrap", "expected_calibration_error": "bootstrap"},
            )
            results["reliability_diagram"] = mc.reliability_diagram(binary_true, binary_score)
            results["expected_calibration_error"] = mc.expected_calibration_error(
                binary_true, binary_score
            )
            results["recall_oriented_thresholds"] = [
                mc.recall_oriented_threshold(binary_true, binary_score, target)
                for target in (0.90, 0.95, 0.99)
            ]

    # Subgroup performance (Section 12.2, healthcare).
    if subgroup_field:
        subgroups: dict[str, list[int]] = {}
        for index, prediction in enumerate(predictions):
            key = str(prediction.get(subgroup_field, "unknown"))
            subgroups.setdefault(key, []).append(index)
        results["subgroups"] = {
            name: {
                **mc.f1_scores([y_true[i] for i in indices], [y_pred[i] for i in indices], labels),
                "support": len(indices),
            }
            for name, indices in sorted(subgroups.items())
        }

    if domain == str(ProjectDomain.CYBERSECURITY):
        results["display_policy"] = {
            # `code`: the note's stable code; the UI builds the note in its own language.
            "code": "cybersecurity",
            "hide_accuracy": True,
            "primary_metric": "pr_auc",
            "note": (
                "Accuracy is not emphasized because of class imbalance; PR-AUC and "
                "FPR at a fixed TPR are the primary indicators."
            ),
        }
    elif domain == str(ProjectDomain.HEALTH):
        results["display_policy"] = {
            "code": "health",
            "primary_metric": "recall",
            "note": "Threshold selection that prioritizes calibration and sensitivity is shown.",
        }
    return results


# Above this rate the average no longer represents the dataset but the minority
# the judge could parse.
HIGH_PARSE_FAILURE_RATE = 0.2


def score_judge(
    predictions: list[dict[str, Any]], criteria: list[str] | None = None
) -> dict[str, Any] | None:
    """Summary of the judge scores AND the judge's own validity.

    Having produced a number does not mean that the number measures something.
    Three signals are reported together:

      - **Uncertainty.** The bootstrap confidence interval of the mean. The score
        is not a proportion (an integer from 1-5), so Wilson is not
        appropriate.
      - **Discrimination.** A judge that gives every example the same score says
        nothing. The number of distinct scores and the standard deviation are written.
      - **Readability.** How many answers could not be parsed. A high rate shows
        that the judge model is not suited for this job.

    Unreadable answers do NOT enter the average as ZERO: zero means "very bad",
    whereas what is known is "the judge said nothing".

    If the judge WAS USED (rows have `judge_scores` or a criteria list came from
    the identity) the block is ALWAYS returned - even if no score could be read.
    Previously None was returned when there was no readable score and the judge
    block dropped out of the report completely: the fact "the judge was used, 100%
    of its answers could not be read" did not show up anywhere.

    `criteria`: the criteria the judge scored (from the identity). The parse
    failure rate is computed per CALL (example x criterion); since the score of an
    example with one unreadable criterion was computed from the remaining criteria,
    the per-example rate looked like zero (the container said 0.0625, the report 0.0).
    """
    used = criteria is not None or any(
        "judge_scores" in p or "judge_score" in p for p in predictions
    )
    if not used:
        return None
    scored = [p for p in predictions if isinstance(p.get("judge_score"), int | float)]

    # Criteria list: identity > criteria seen in the rows (read + unreadable).
    criterion_keys: list[str] = list(criteria or [])
    if not criterion_keys:
        seen: set[str] = set()
        for row in predictions:
            seen.update(str(k) for k in (row.get("judge_scores") or {}))
            seen.update(str(k) for k in (row.get("judge_unparsed") or []))
        criterion_keys = sorted(seen)

    attempted = 0
    failed = 0
    failed_by_criterion: dict[str, int] = dict.fromkeys(criterion_keys, 0)
    for row in predictions:
        parsed = row.get("judge_scores") or {}
        for key in criterion_keys:
            attempted += 1
            if not isinstance(parsed.get(key), int | float):
                failed += 1
                failed_by_criterion[key] += 1

    per_criterion: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in scored:
        for key, value in (row.get("judge_scores") or {}).items():
            per_criterion[key] = per_criterion.get(key, 0.0) + float(value)
            counts[key] = counts.get(key, 0) + 1

    total = len(predictions)
    summary: dict[str, Any] = {
        "mean": None,
        "scored_count": len(scored),
        "unscored_count": total - len(scored),
        "criteria": criterion_keys,
        "per_criterion": {k: round(v / counts[k], 4) for k, v in per_criterion.items()},
        # Unreadable answer rate: per judge CALL. A high rate shows that the judge
        # model is not suited for this job; the average represents only the
        # parseable minority.
        "parse_failure_rate": (
            round(failed / attempted, 4)
            if attempted
            else (round((total - len(scored)) / total, 4) if total else None)
        ),
        "parse_failure_basis": "call" if attempted else "sample",
        "per_criterion_parse_failure_rate": {
            key: round(value / total, 4) if total else None
            for key, value in failed_by_criterion.items()
        },
        # The rate of examples with no score at all (the old definition) is kept separately.
        "unscored_sample_rate": round((total - len(scored)) / total, 4) if total else None,
    }
    if not scored:
        summary.update(
            {
                "std_dev": None,
                "distinct_scores": 0,
                "degenerate_criteria": [],
                "degenerate": False,
                "no_readable_scores": True,
            }
        )
        return apply_judge_validity(summary)

    values = [float(p["judge_score"]) for p in scored]
    mean = sum(values) / len(values)
    distinct = sorted({round(v, 4) for v in values})
    variance = sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1)
    summary.update(
        {
            "mean": round(mean, 4),
            "std_dev": round(variance**0.5, 4),
            "distinct_scores": len(distinct),
            "confidence": unc.summarize(
                sample_count=len(scored),
                intervals={
                    "judge_score": unc.bootstrap_ci(
                        scored,
                        lambda sample: (
                            sum(float(p["judge_score"]) for p in sample) / max(1, len(sample))
                        ),
                    )
                },
            ),
        }
    )

    # Discrimination PER CRITERION. A single criterion can stay constant while the
    # overall average looks variable; that means the criterion measures nothing.
    per_criterion_values: dict[str, set[float]] = {}
    for row in scored:
        for key, value in (row.get("judge_scores") or {}).items():
            per_criterion_values.setdefault(key, set()).add(float(value))
    summary["degenerate_criteria"] = sorted(
        key for key, values in per_criterion_values.items() if len(values) <= 1
    )

    # A judge that does not discriminate is useless even if it produces a high
    # average. That NEEDS TO BE SAID; the user looks at the number and decides.
    summary["degenerate"] = len(distinct) <= 1

    # The verdict is NOT given HERE. The signals from the scores are recorded;
    # AFTER the judge's identity and the position swap observations are read back,
    # `apply_judge_validity` evaluates them all together.
    # If the verdict were given in two places, one would drift from the other.
    return apply_judge_validity(summary)


# Judge validity verdicts. Being three-valued is deliberate: "not measured" and
# "passed" are not the same thing, and a single flag cannot tell them apart.
JUDGE_TRUSTED = "trusted"
JUDGE_UNVERIFIED = "unverified"
JUDGE_UNTRUSTED = "untrusted"

CHECK_PASSED = "passed"
CHECK_FAILED = "failed"
CHECK_NOT_MEASURED = "not_measured"

# How much higher the gold answer is expected to be scored than the model's answer
# - as a fraction of the scale width. On a 1-5 scale 0.05 is
# 0.2 points.
REFERENCE_GAP_RATIO = 0.05


def apply_judge_validity(summary: dict[str, Any]) -> dict[str, Any]:
    """The judge's own validity: in one place, a three-valued verdict.

    Why three-valued
    ----------------
    At first `trustworthy` was a single boolean and looked at only TWO things:
    whether the scores discriminate and whether the answers can be read. When both
    passed it said "trustworthy".

    But there were things we did not measure. A study on 21 judges
    (arXiv 2606.19544) found serious position bias in two PRODUCTION judges with
    test-retest reliability >0.95. So it is possible to pass all the tests and
    still be biased.

    A boolean cannot express this. `untrusted` means "a check FAILED",
    `unverified` "no check failed but NOT all were MEASURED",
    `trusted` "all were measured and passed". Rounding the middle value up would
    present something unmeasured as measured.

    This function is IDEMPOTENT: it is called once before the observations are
    read back and once more after, and the second call produces the same result
    with more checks.
    """
    checks: list[dict[str, Any]] = []

    # Each check is described in two forms: `detail` (the server's sentence; a
    # fallback for API clients and the old UI) and `code` + `params` (the UI builds
    # the sentence in its own language, with the numbers in its own format). For a
    # check with several reasons, `parts` carries the code of each reason in order.
    def add(
        name: str,
        status: str,
        detail: str,
        code: str,
        params: dict[str, Any] | None = None,
        parts: list[dict[str, Any]] | None = None,
    ) -> None:
        check: dict[str, Any] = {
            "name": name,
            "status": status,
            "detail": detail,
            "code": code,
            "params": params or {},
        }
        if parts:
            check["parts"] = parts
        checks.append(check)

    # 1. Discrimination: a judge that gives everything the same score measures nothing.
    if summary.get("mean") is None:
        add(
            "discrimination",
            CHECK_NOT_MEASURED,
            "The judge produced no readable score for any sample; discrimination could not "
            "be measured.",
            "no_readable_score",
        )
    elif summary.get("degenerate"):
        add(
            "discrimination",
            CHECK_FAILED,
            "The judge gave every sample the same score; the score does not discriminate "
            "and cannot be used for comparison.",
            "all_same_score",
        )
    elif summary.get("degenerate_criteria"):
        add(
            "discrimination",
            CHECK_FAILED,
            "These criteria gave every sample the same score and measure "
            f"nothing: {', '.join(summary['degenerate_criteria'])}.",
            "degenerate_criteria",
            {"criteria": list(summary["degenerate_criteria"])},
        )
    else:
        add(
            "discrimination",
            CHECK_PASSED,
            f"Scores took {summary.get('distinct_scores')} distinct values.",
            "distinct_scores",
            {"distinct_scores": summary.get("distinct_scores")},
        )

    # 2. Readability.
    rate = summary.get("parse_failure_rate")
    if rate is None:
        add(
            "readability",
            CHECK_NOT_MEASURED,
            "The unreadable-answer rate was not computed.",
            "parse_rate_unknown",
        )
    elif rate >= HIGH_PARSE_FAILURE_RATE:
        add(
            "readability",
            CHECK_FAILED,
            f"{rate * 100:.0f}% of samples could not be scored: the judge did not produce "
            "a readable number. The mean represents only the parseable minority; "
            "choose a more capable judge model.",
            "parse_failures_high",
            {"unreadable_fraction": rate},
        )
    else:
        add(
            "readability",
            CHECK_PASSED,
            f"Unreadable-answer rate: {rate * 100:.1f}%.",
            "parse_failures_low",
            {"unreadable_fraction": rate},
        )

    # 3. Reference discrimination. This check was PROMISED in the module
    #    description but was NOT DONE anywhere: `reference_mean` was computed and
    #    shown on screen, and was never compared with the model's mean.
    reference_mean = summary.get("reference_mean")
    model_mean = summary.get("mean")
    scale = summary.get("scale")
    if not isinstance(reference_mean, int | float) or not isinstance(model_mean, int | float):
        add(
            "reference_discrimination",
            CHECK_NOT_MEASURED,
            "The reference check was not run (reference_probe may be off).",
            "reference_not_run",
        )
    else:
        span = (
            float(scale[1]) - float(scale[0])
            if isinstance(scale, list | tuple) and len(scale) == 2
            else 4.0
        )
        gap = float(reference_mean) - float(model_mean)
        if gap >= span * REFERENCE_GAP_RATIO:
            add(
                "reference_discrimination",
                CHECK_PASSED,
                f"The gold answer scored {gap:.2f} points higher than the model's answer.",
                "reference_higher",
                {"gap": round(gap, 2)},
            )
        else:
            add(
                "reference_discrimination",
                CHECK_FAILED,
                "The gold answer did not score higher than the model's answer "
                f"(difference {gap:+.2f}). There are two readings: the judge may not "
                "discriminate, or the model may truly be at reference level. Either way "
                "these scores CANNOT separate the model from the reference; check a few "
                "samples by hand.",
                "reference_not_higher",
                {"gap_delta": round(gap, 2)},
            )

    # 4. Position bias. If it was not measured it does NOT COUNT as "passed".
    #
    #    A measurement with few pairs (underpowered) or with most pairs unreadable
    #    does NOT COUNT as "passed" either: with 7 of 8 pairs unreadable, "passed"
    #    was being said based on the ONE remaining pair. When bias is seen, however,
    #    it FAILS even with few examples - that is the cautious direction; saying
    #    "passed" needs enough evidence, saying "failed" does not.
    position = summary.get("position")
    if not isinstance(position, dict) or not position.get("measured"):
        add(
            "position_bias",
            CHECK_NOT_MEASURED,
            "The position swap was not run, or no pair produced a readable preference; "
            "the judge's position bias is unknown.",
            "position_not_run",
        )
    else:
        pair_count = int(position.get("pair_count") or 0)
        unreadable = int(position.get("unreadable_count") or 0)
        unreadable_rate = unreadable / (pair_count + unreadable) if pair_count + unreadable else 0.0
        reliable = not position.get("underpowered") and unreadable_rate < HIGH_PARSE_FAILURE_RATE
        caveat = (
            f"Only {pair_count} readable pairs "
            f"({unreadable} unreadable; at least {judge.MIN_POSITION_PROBE} needed)."
        )
        caveat_params = {
            "pair_count": pair_count,
            "unreadable_count": unreadable,
            "minimum_pairs": judge.MIN_POSITION_PROBE,
        }
        if position.get("position_biased") or position.get("inconsistent"):
            detail = " ".join(position.get("warnings") or [])
            # The reasons come from the position measurement's own warning codes;
            # they are added when it is pulled to the end with too little evidence.
            # For a measurement without codes (old) the reasons cannot be built:
            # `parts` stays empty and the UI uses the generic `position_failed` sentence.
            parts = [
                item
                for item in position.get("warning_items") or []
                if isinstance(item, dict) and item.get("code")
            ]
            if parts and not reliable:
                parts.append({"code": "position_caveat", "params": caveat_params})
            add(
                "position_bias",
                CHECK_FAILED,
                detail if reliable else f"{detail} {caveat}",
                "position_failed",
                {
                    "first_position_rate": position.get("first_position_rate"),
                    "conflict_rate": position.get("conflict_rate"),
                },
                parts,
            )
        elif not reliable:
            add(
                "position_bias",
                CHECK_NOT_MEASURED,
                f"{caveat} With this little evidence the absence of bias cannot be "
                "claimed; it counts as not measured.",
                "position_unreliable",
                caveat_params,
            )
        else:
            add(
                "position_bias",
                CHECK_PASSED,
                f"First-slot rate {position.get('first_position_rate')} "
                f"(unbiased value 0.50), conflict rate {position.get('conflict_rate')}.",
                "position_passed",
                {
                    "first_position_rate": position.get("first_position_rate"),
                    "conflict_rate": position.get("conflict_rate"),
                },
            )

    # 5. Human agreement. This check is filled by a separate operation
    #    (see services/judge_agreement); here only its PRESENCE is checked
    #    - if missing it counts as not measured. A kappa computed on few items
    #    (underpowered, below `agreement.MIN_ITEMS`) is noise: it does NOT COUNT as
    #    "passed" even if it clears the floor; below the floor it fails.
    human = summary.get("human_agreement")
    if not isinstance(human, dict) or human.get("kappa") is None:
        add(
            "human_agreement",
            CHECK_NOT_MEASURED,
            "Not compared with a human reference set; the judge's validity rests only on "
            "its own internal consistency.",
            "human_not_compared",
        )
    elif not human.get("meets_floor"):
        add(
            "human_agreement",
            CHECK_FAILED,
            f"Human agreement kappa={human['kappa']} ({human.get('interpretation')}), "
            f"required floor {human.get('floor')}. Raw agreement looks like "
            f"{(human.get('raw_agreement') or 0) * 100:.0f}%, but "
            f"{(human.get('inflation') or 0) * 100:.0f} points of it are due to chance.",
            "human_below_floor",
            {
                "kappa": human["kappa"],
                # The verbal interpretation (`agreement.interpret`) is ASCII Turkish;
                # the UI translates it to the label in its own language.
                "interpretation": human.get("interpretation"),
                "floor": human.get("floor"),
                "raw_agreement_fraction": human.get("raw_agreement") or 0,
                "inflation_points": round((human.get("inflation") or 0) * 100),
            },
        )
    elif human.get("underpowered"):
        add(
            "human_agreement",
            CHECK_NOT_MEASURED,
            f"Human agreement kappa={human['kappa']}, but over only "
            f"{human.get('item_count')} items (at least {human.get('minimum_items')} "
            "needed); at that size kappa is noise and does not count as measured.",
            "human_underpowered",
            {
                "kappa": human["kappa"],
                "item_count": human.get("item_count"),
                "minimum_items": human.get("minimum_items"),
            },
        )
    else:
        add(
            "human_agreement",
            CHECK_PASSED,
            f"Human agreement kappa={human['kappa']} ({human.get('interpretation')}).",
            "human_passed",
            {"kappa": human["kappa"], "interpretation": human.get("interpretation")},
        )

    failed = [c for c in checks if c["status"] == CHECK_FAILED]
    unmeasured = [c for c in checks if c["status"] == CHECK_NOT_MEASURED]
    if failed:
        verdict = JUDGE_UNTRUSTED
    elif unmeasured:
        verdict = JUDGE_UNVERIFIED
    else:
        verdict = JUDGE_TRUSTED

    summary["validity"] = {
        "verdict": verdict,
        "checks": checks,
        "failed": [c["name"] for c in failed],
        "not_measured": [c["name"] for c in unmeasured],
    }
    warnings = [c["detail"] for c in failed] + [c["detail"] for c in unmeasured]
    if warnings:
        summary["warnings"] = warnings
        summary["warning"] = warnings[0]
    else:
        summary.pop("warnings", None)
        summary.pop("warning", None)
    # Derived from ONE source. If it were computed with a separate condition, the
    # verdict and the flag would drift apart over time - the recurring bug class
    # in this repository.
    summary["trustworthy"] = verdict == JUDGE_TRUSTED
    return summary


# Loss definitions. `eval/loss` in training (SFT, default
# train_on_completions_only) is ONLY over the response tokens. The old evaluation
# runner computed the loss over the whole sequence INCLUDING the prompt, and both
# appeared under the same name (`eval_loss`): in a live run evaluation 3.92,
# training 2.94 - two numbers that cannot be compared.
# The runner now writes `loss_scope` on every row. The `completion`-scoped loss
# carries the name `eval_loss`; a loss with an unknown scope (old) is reported under
# a SEPARATE name so the same name does not show two different numbers.
LOSS_SCOPE_COMPLETION = "completion"
LOSS_DEFINITIONS = {
    "eval_loss": (
        "Mean negative log-likelihood per sample over the reference answer tokens only "
        "(prompt tokens masked); averaged over samples. Same scope as eval/loss in "
        "training (the splits may differ)."
    ),
    "eval_loss_full_sequence": (
        "Mean loss over the whole chat sequence INCLUDING the prompt (old runner). "
        "NOT COMPARABLE with eval/loss in training."
    ),
}


def score_llm(
    predictions: list[dict[str, Any]], *, judge_criteria: list[str] | None = None
) -> dict[str, Any]:
    loss_rows = [p for p in predictions if isinstance(p.get("loss"), int | float)]
    losses = [float(p["loss"]) for p in loss_rows]
    results: dict[str, Any] = {"support": len(predictions)}
    loss_key, perplexity_key = "eval_loss", "perplexity"
    if loss_rows and not all(p.get("loss_scope") == LOSS_SCOPE_COMPLETION for p in loss_rows):
        loss_key, perplexity_key = "eval_loss_full_sequence", "perplexity_full_sequence"
    if losses:
        mean_loss = sum(losses) / len(losses)
        results[loss_key] = round(mean_loss, 6)
        results[perplexity_key] = mc.perplexity(mean_loss)
        results["loss_definition"] = {"key": loss_key, "text": LOSS_DEFINITIONS[loss_key]}
    references = [str(p["y_true"]) for p in predictions if p.get("y_true") is not None]
    hypotheses = [str(p["y_pred"]) for p in predictions if p.get("y_pred") is not None]
    intervals: dict[str, tuple[float, float] | None] = {}
    methods: dict[str, str] = {}
    if references and len(references) == len(hypotheses):
        results["exact_match"] = mc.exact_match(references, hypotheses)
        results["rouge_l"] = mc.rouge_l(references, hypotheses)
        # Both are means of PER-EXAMPLE scores; resampling is done on the scores.
        # This way ROUGE-L's LCS is computed ONCE, not 1000 times.
        per_item_match = [
            1.0 if reference.strip() == hypothesis.strip() else 0.0
            for reference, hypothesis in zip(references, hypotheses, strict=True)
        ]
        intervals["exact_match"] = unc.bootstrap_mean_ci(per_item_match)
        intervals["rouge_l"] = unc.bootstrap_mean_ci(mc.rouge_l_scores(references, hypotheses))
        methods["exact_match"] = "bootstrap"
        methods["rouge_l"] = "bootstrap"
        # Normalized score (SEPARATE, like WER in ASR): case and punctuation
        # differences are ignored. Raw ROUGE-L does not match "Ankara." with "ankara";
        # in the Turkish Dolly comparison raw 0.270, normalized ~0.32 (2026-10-13).
        folded_refs = [mc.normalize_text(text) for text in references]
        folded_hyps = [mc.normalize_text(text) for text in hypotheses]
        folded_match = [
            1.0 if reference == hypothesis else 0.0
            for reference, hypothesis in zip(folded_refs, folded_hyps, strict=True)
        ]
        folded_rouge = mc.rouge_l_scores(folded_refs, folded_hyps)
        results["exact_match_normalized"] = round(sum(folded_match) / len(folded_match), 6)
        results["rouge_l_normalized"] = round(sum(folded_rouge) / len(folded_rouge), 6)
        intervals["exact_match_normalized"] = unc.bootstrap_mean_ci(folded_match)
        intervals["rouge_l_normalized"] = unc.bootstrap_mean_ci(folded_rouge)
        methods["exact_match_normalized"] = "bootstrap"
        methods["rouge_l_normalized"] = "bootstrap"

    intervals[loss_key] = unc.bootstrap_mean_ci(losses)
    methods[loss_key] = "bootstrap"
    # Perplexity is the exp of the loss. exp is MONOTONIC: exponentiating the ends
    # of the percentile interval gives the perplexity interval. Running a separate
    # bootstrap would be unnecessary and MISLEADING - two separate intervals might
    # not agree with each other.
    loss_interval = intervals[loss_key]
    if loss_interval is not None:
        low, high = loss_interval
        intervals[perplexity_key] = (mc.perplexity(low), mc.perplexity(high))
        # Language-independent display; the UI builds the text from the code
        # (previously "eval_loss araliginin exp'i" showed up in Turkish in the English UI).
        methods[perplexity_key] = f"exp({loss_key})"

    results["confidence"] = unc.summarize(
        sample_count=len(predictions), intervals=intervals, methods=methods
    )
    # With LLM-as-judge on, the predictions carry `judge_score`. `exact_match`
    # and ROUGE-L are weak proxies for instruction following; the rubric score is
    # put NEXT TO them, it does not replace them.
    judge_summary = score_judge(predictions, judge_criteria)
    if judge_summary is not None:
        results["judge"] = judge_summary
        if judge_summary.get("mean") is not None:
            results["judge_score"] = judge_summary["mean"]
        # The judge score's interval was computed inside the `judge` block and was
        # never carried to the TOP block: `judge_score` was the only metric in the
        # report WITHOUT AN INTERVAL. Its n is different too - not the total number of
        # examples but the number of SCORABLE examples (unreadable answers do not
        # enter the average). The evidence row reads this via `judge.scored_count`.
        judge_interval = ((judge_summary.get("confidence") or {}).get("intervals") or {}).get(
            "judge_score"
        )
        if judge_interval:
            _merge_intervals(
                results,
                {"judge_score": (float(judge_interval[0]), float(judge_interval[1]))},
                {"judge_score": "bootstrap"},
                sample_count=int(judge_summary.get("scored_count") or 0),
            )
    return results


def score_asr(predictions: list[dict[str, Any]], *, turkish: bool = True) -> dict[str, Any]:
    """ASR metrics.

    `turkish`: whether Turkish-specific rules (I/i correction, number reading)
    are applied when computing the normalized WER/CER.

    This option was wired into the TRAINING script but not into the evaluation
    pipeline: for the same data training would produce one WER, the separate
    evaluation another, and the user would have no way to explain the
    difference. Both pipelines read the same setting.
    """
    references = [str(p["y_true"]) for p in predictions]
    hypotheses = [str(p["y_pred"]) for p in predictions]
    audio_seconds = sum(float(p.get("duration", 0) or 0) for p in predictions)
    processing_seconds = sum(float(p.get("processing_seconds", 0) or 0) for p in predictions)
    results = mc.asr_metrics(
        references,
        hypotheses,
        audio_seconds=audio_seconds or None,
        processing_seconds=processing_seconds or None,
        turkish=turkish,
    )

    # WER is NOT a proportion (edit distance / word count, can exceed
    # 1); Wilson is not appropriate, bootstrap is.
    # WER/CER are NOT proportions (total edit distance / total
    # words, can exceed 1); Wilson is not appropriate, bootstrap is. And
    # since they are not means, no shortcut is possible either: they are
    # recomputed from scratch on each iteration. The four metrics see the SAME resamples.
    def _asr(sample: Sequence[Any]) -> dict[str, Any]:
        return mc.asr_metrics(
            [str(p["y_true"]) for p in sample],
            [str(p["y_pred"]) for p in sample],
            turkish=turkish,
        )

    # `asr_metrics` produces the four metrics in ONE call; if a separate function
    # were given for each, the same computation would run four times per resample.
    asr_keys = [
        key for key in ("wer_raw", "cer_raw", "wer_normalized", "cer_normalized") if key in results
    ]
    intervals = unc.bootstrap_vector(predictions, _asr, asr_keys)
    if "rtf" in results:
        # RTF is a ratio of totals; on a resample both totals are
        # recomputed.
        def _rtf(sample: Sequence[Any]) -> float | None:
            audio = sum(float(p.get("duration", 0) or 0) for p in sample)
            processing = sum(float(p.get("processing_seconds", 0) or 0) for p in sample)
            return processing / audio if audio else None

        intervals.update(unc.bootstrap_many(predictions, {"rtf": _rtf}))

    results["confidence"] = unc.summarize(
        sample_count=len(predictions),
        intervals=intervals,
        methods=dict.fromkeys(intervals, "bootstrap"),
    )
    return results


def score_embedding(predictions: list[dict[str, Any]], k_values: list[int]) -> dict[str, Any]:
    """Retrieval metrics.

    NO confidence interval was computed on this path: `recall@5` showed up as a
    single decimal number, and you could not tell whether it was measured on 30
    queries or 3000. The other three task types had intervals; this one did not,
    and nobody had noticed the difference.
    """

    def _counts(rows: Sequence[Any]) -> list[int | None] | None:
        # Total number of relevant items (including those not retrieved). Without it
        # recall and nDCG cannot be computed; `retrieval_metrics` produces only MRR
        # and hit_rate. It is not GUESSED from the retrieved items - that was the old
        # inflated definition.
        values = [p.get("relevant_count") for p in rows]
        if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            return values
        return None

    ranked = [list(p.get("relevance", [])) for p in predictions]
    relevant_counts = _counts(predictions)
    results: dict[str, Any] = {
        **mc.retrieval_metrics(ranked, k_values, relevant_counts),
        "support": len(predictions),
    }
    if relevant_counts is None:
        results["undefined_metrics"] = {
            f"{name}@{k}": (
                "The prediction file has no total relevant document count per query "
                "(relevant_count); recall and nDCG computed from the retrieved results "
                "would be inflated, so they are not reported."
            )
            for name in ("recall", "ndcg")
            for k in k_values
        }

    # `retrieval_metrics` produces recall and nDCG together for each k; a separate
    # call per metric would run the same computation seven times.
    def _retrieval(sample: Sequence[Any]) -> dict[str, Any]:
        return mc.retrieval_metrics(
            [list(p.get("relevance", [])) for p in sample], k_values, _counts(sample)
        )

    keys = [
        key
        for key, value in results.items()
        if key != "support" and isinstance(value, int | float) and not isinstance(value, bool)
    ]
    intervals = unc.bootstrap_vector(predictions, _retrieval, keys)
    results["confidence"] = unc.summarize(
        sample_count=len(predictions),
        intervals=intervals,
        methods=dict.fromkeys(intervals, "bootstrap"),
    )
    return results


def latency_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Inference latency. Quality alone is not enough to make a decision.

    The sentence "this change raised accuracy by 3% but increased latency by 10%"
    can only be built with this measurement. Previously only the total time
    (`processing_seconds`) was collected and shown nowhere; on the
    classification path it was not measured at all.

    Percentiles matter: the mean hides a few slow examples. p95 makes those
    examples visible.
    """
    samples = sorted(
        float(p["processing_seconds"])
        for p in predictions
        if p.get("processing_seconds") is not None
    )
    if not samples:
        # If it was not measured it is not made up.
        return {"measured": False, "sample_count": 0}

    def percentile(fraction: float) -> float:
        if len(samples) == 1:
            return samples[0]
        position = fraction * (len(samples) - 1)
        low = int(position)
        high = min(low + 1, len(samples) - 1)
        weight = position - low
        return samples[low] * (1 - weight) + samples[high] * weight

    total = sum(samples)
    return {
        "measured": True,
        "sample_count": len(samples),
        "total_seconds": round(total, 4),
        "mean_ms": round(total / len(samples) * 1000, 3),
        "p50_ms": round(percentile(0.50) * 1000, 3),
        "p95_ms": round(percentile(0.95) * 1000, 3),
        "p99_ms": round(percentile(0.99) * 1000, 3),
        "max_ms": round(samples[-1] * 1000, 3),
        "examples_per_second": round(len(samples) / total, 3) if total > 0 else None,
    }


async def previous_version_baseline(
    session: AsyncSession, eval_run: EvaluationRun
) -> dict[str, Any]:
    """Results of the previous version measured on the SAME gold set.

    The UI offered this baseline but it was computed for NO task type: the user
    picked "Previous version" and silently got a report without a baseline. A
    meaningful comparison requires the same query/data set, so it is looked up via
    the same `suite_id`.
    """
    previous = (
        await session.execute(
            select(EvaluationRun)
            .where(EvaluationRun.suite_id == eval_run.suite_id)
            .where(EvaluationRun.id != eval_run.id)
            .where(EvaluationRun.status == str(EvaluationStatus.COMPLETED))
            .where(EvaluationRun.model_version_id.is_not(None))
            .where(EvaluationRun.model_version_id != eval_run.model_version_id)
            .order_by(EvaluationRun.finished_at.desc().nullslast())
            .limit(1)
        )
    ).scalar_one_or_none()

    if previous is None:
        return {
            "kind": "previous_version",
            "available": False,
            "note": "No other version has been measured on this gold set.",
        }
    suite = await session.get(EvaluationSuite, eval_run.suite_id)
    mismatch = precision_mismatch(suite, eval_run, previous) if suite is not None else None
    if mismatch is not None:
        return {
            "kind": "previous_version",
            "available": False,
            "note": (
                "The previous version was measured at a different precision "
                f"({mismatch['other'] or 'unrecorded'} / this run {mismatch['candidate']}); "
                "they cannot be compared. Re-evaluate the previous version on the same suite."
            ),
            "precision_mismatch": mismatch,
            "evaluation_run_id": str(previous.id),
        }

    metrics = {
        key: float(value)
        for key, value in (previous.results_json or {}).items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }
    if not metrics:
        return {
            "kind": "previous_version",
            "available": False,
            "note": "The previous run has no numeric metrics.",
        }
    return {
        "kind": "previous_version",
        "available": True,
        "metrics": metrics,
        "model_version_id": str(previous.model_version_id),
        "evaluation_run_id": str(previous.id),
    }


def compute_baseline(
    predictions: list[dict[str, Any]], *, kind: str, task_type: str, seed: int = 42
) -> dict[str, Any]:
    """Baseline requirement (Section 12.3)."""
    if kind == "none" or not predictions:
        return {"kind": kind, "available": False}

    if task_type == str(TaskType.TEXT_CLASSIFICATION):
        y_true = [str(p["y_true"]) for p in predictions]
        labels = sorted(set(y_true))
        if kind == "majority":
            majority = Counter(y_true).most_common(1)[0][0]
            y_pred = [majority] * len(y_true)
        elif kind == "random":
            rng = random.Random(seed)
            y_pred = [rng.choice(labels) for _ in y_true]
        else:
            return {
                "kind": kind,
                "available": False,
                "note": f"'{kind}' is not computed on this path.",
            }
        return {
            "kind": kind,
            "available": True,
            "metrics": mc.f1_scores(y_true, y_pred, labels),
        }

    return {
        "kind": kind,
        "available": False,
        "note": "No automatic baseline is computed for this task type.",
    }


def _prediction_confidence(prediction: dict[str, Any]) -> float:
    confidence = prediction.get("confidence")
    if isinstance(confidence, int | float):
        return float(confidence)
    probabilities = prediction.get("probabilities")
    if isinstance(probabilities, list) and probabilities:
        return max(float(v) for v in probabilities)
    return float(prediction.get("y_score", 0) or 0)


def error_analysis(
    predictions: list[dict[str, Any]], *, task_type: str, top_n: int
) -> dict[str, Any]:
    """The N most wrong / highest-loss examples (Section 12.5)."""
    if top_n <= 0 or not predictions:
        return {"top_errors": [], "by_cell": {}}

    if task_type == str(TaskType.TEXT_CLASSIFICATION):
        wrong = [p for p in predictions if str(p["y_true"]) != str(p["y_pred"])]
        # "Most confident wrong ones": by the probability of the PREDICTED class.
        # `y_score` is the probability of the model's LAST class; if the prediction
        # is another class, the ordering was meaningless.
        wrong.sort(key=lambda p: -_prediction_confidence(p))
        by_cell: dict[str, list[dict[str, Any]]] = {}
        for prediction in wrong:
            cell = f"{prediction['y_true']}->{prediction['y_pred']}"
            by_cell.setdefault(cell, []).append(
                {
                    "id": prediction.get("id"),
                    "text": str(prediction.get("text", ""))[:500],
                    "y_true": prediction.get("y_true"),
                    "y_pred": prediction.get("y_pred"),
                    "y_score": prediction.get("y_score"),
                }
            )
        return {
            "top_errors": [
                {
                    "id": p.get("id"),
                    "text": str(p.get("text", ""))[:500],
                    "y_true": p.get("y_true"),
                    "y_pred": p.get("y_pred"),
                    "y_score": p.get("y_score"),
                }
                for p in wrong[:top_n]
            ],
            "by_cell": {k: v[:20] for k, v in by_cell.items()},
            "error_count": len(wrong),
        }

    scored = [p for p in predictions if isinstance(p.get("loss"), int | float)]
    scored.sort(key=lambda p: -float(p["loss"]))
    return {
        "top_errors": [
            {
                "id": p.get("id"),
                "input": str(p.get("text", ""))[:500],
                "y_true": str(p.get("y_true", ""))[:500],
                "y_pred": str(p.get("y_pred", ""))[:500],
                "loss": round(float(p["loss"]), 6),
            }
            for p in scored[:top_n]
        ],
        "by_cell": {},
        "error_count": len(scored),
    }


async def score_evaluation_run(session: AsyncSession, eval_run: EvaluationRun) -> dict[str, Any]:
    """Reads the predictions file, produces the full report and saves it."""
    from app.models.dataset import DatasetVersion

    suite = await get_suite(session, eval_run.suite_id)
    project = (
        await session.execute(select(Project).where(Project.id == eval_run.project_id))
    ).scalar_one()
    config = suite.metric_config_json or {}
    predictions = await load_predictions(eval_run.id)
    if not predictions:
        raise ValidationError("The prediction file is empty.", code="empty_predictions")

    judge_identity = await load_judge_metadata(eval_run.id)
    raw_criteria = (judge_identity or {}).get("criteria")
    judge_criteria = (
        [str(c) for c in raw_criteria] if isinstance(raw_criteria, list) and raw_criteria else None
    )

    positive_label = config.get("positive_label")
    raw_negatives = config.get("negative_labels")
    negative_labels = (
        [str(v) for v in raw_negatives]
        if isinstance(raw_negatives, list) and raw_negatives
        else None
    )

    task_type = suite.task_type
    if task_type == str(TaskType.TEXT_CLASSIFICATION):
        results = score_classification(
            predictions,
            domain=project.domain,
            tpr_targets=[float(v) for v in config.get("tpr_operating_points", [0.9, 0.95, 0.99])],
            subgroup_field=config.get("subgroup_field"),
            compute_calibration=bool(config.get("compute_calibration", False)),
            positive_label=str(positive_label) if positive_label is not None else None,
            negative_labels=negative_labels,
        )
    elif task_type == str(TaskType.ASR):
        results = score_asr(predictions, turkish=bool(config.get("turkish_normalization", True)))
    elif task_type == str(TaskType.EMBEDDING):
        results = score_embedding(predictions, [int(k) for k in config.get("k_values", [1, 5, 10])])
    elif task_type == str(TaskType.AUDIO_CLASSIFICATION):
        results = score_classification(
            predictions,
            domain=project.domain,
            tpr_targets=[0.9, 0.95, 0.99],
            subgroup_field=config.get("subgroup_field"),
            compute_calibration=False,
            positive_label=str(positive_label) if positive_label is not None else None,
            negative_labels=negative_labels,
        )
    else:
        results = score_llm(predictions, judge_criteria=judge_criteria)

    # The judge's identity is put NEXT TO the scores, not IN PLACE of them: the
    # backend recomputes the numbers from the predictions, the container's do not
    # override them. Only the "what produced this" information comes here.
    if judge_identity and isinstance(results.get("judge"), dict):
        merged = {**results["judge"], **judge_identity}
        # Raw observations are TURNED into a rate; the list the container wrote does
        # not enter the report as is. The computation is done here so that how it
        # was produced can be checked.
        probe = merged.pop("position_probe", None)
        if isinstance(probe, dict):
            position = judge.summarize_position_probe(probe.get("pairs"))
            if position is not None:
                position["criterion"] = probe.get("criterion")
                position["skipped_identical"] = probe.get("skipped_identical")
                merged["position"] = position
        # After the identity and observations arrive the verdict is given AGAIN:
        # the first call could not see the position swap and the reference gap.
        results["judge"] = apply_judge_validity(merged)
        # If there is no readable score at all, the `judge_score` metric is NOT
        # PRODUCED; the judge block still stays in the report and says why.
        if merged.get("mean") is not None:
            results["judge_score"] = merged["mean"]
        else:
            results.pop("judge_score", None)

    baseline_kind = str(eval_run.baseline_kind or config.get("baseline", "majority"))
    if baseline_kind == "previous_version":
        baseline = await previous_version_baseline(session, eval_run)
    else:
        baseline = compute_baseline(predictions, kind=baseline_kind, task_type=task_type)
    if baseline.get("available") and baseline.get("metrics"):
        deltas = {}
        for key, value in baseline["metrics"].items():
            candidate = results.get(key)
            if isinstance(candidate, int | float):
                deltas[key] = round(float(candidate) - float(value), 6)
        baseline["deltas"] = deltas

    analysis = error_analysis(
        predictions,
        task_type=task_type,
        top_n=int(config.get("error_analysis_top_n", 50)),
    )

    # Latency comes from the same place for every task type; it is stored together
    # with the quality metrics so the comparison can show both.
    results["latency"] = latency_metrics(predictions)
    # Precision of the measurement (the executor writes it to the run): the report
    # shows it, the promotion gate and the previous-version comparison look for the
    # same precision.
    precision = (eval_run.target_json or {}).get("precision")
    if isinstance(precision, dict):
        results["precision"] = precision

    # Evidence block: next to each metric, where it comes from. Without this block
    # two results could be put side by side, but it could not be proven that they
    # were measured on the SAME data - `split_hash` and the suite identity were
    # never carried into the result.
    suite_version_value = ev.suite_version(
        task_type=suite.task_type,
        modality=suite.modality,
        dataset_version_id=str(suite.dataset_version_id),
        metric_config=config,
    )
    suite_version_row = (
        await session.execute(
            select(DatasetVersion).where(DatasetVersion.id == suite.dataset_version_id)
        )
    ).scalar_one_or_none()
    # The MEASURED split is written to the evidence context. Previously, on a split
    # that did not exist, the runner silently fell back to validation (else train)
    # and the evidence looked "complete"; now the runner stops (see evaluate.py)
    # and the context says how many of how many rows of which split were measured.
    split_name = eval_split(config)
    results["evidence"] = ev.build(
        results,
        split_hash=suite_version_row.split_hash if suite_version_row else None,
        content_hash=suite_version_row.content_hash if suite_version_row else None,
        dataset_version_id=str(suite.dataset_version_id),
        suite_version_value=suite_version_value,
        row_count=suite_version_row.row_count if suite_version_row else None,
        split=split_name,
        split_row_count=dataset_facts.split_counts(suite_version_row).get(split_name),
        evaluated_count=len(predictions),
    )

    eval_run.results_json = results
    eval_run.baseline_comparison_json = baseline
    eval_run.error_analysis_json = analysis
    eval_run.status = str(EvaluationStatus.COMPLETED)
    eval_run.finished_at = utcnow()

    # Metric rows and evidence rows are produced from the SAME key set. If there
    # were two separate conditions, one would drift from the other and a metric
    # without evidence would show up in the database.
    for key in ev.metric_keys(results):
        session.add(EvaluationMetric(eval_run_id=eval_run.id, key=key, value=float(results[key])))
    for name, subgroup in (results.get("subgroups") or {}).items():
        for key, value in subgroup.items():
            if isinstance(value, int | float):
                session.add(
                    EvaluationMetric(
                        eval_run_id=eval_run.id,
                        key=key,
                        value=float(value),
                        subgroup=name,
                    )
                )
    await session.flush()
    log.info("evaluation.scored", eval_run_id=str(eval_run.id), task_type=task_type)
    return results


# The evaluation pipeline can run these task types END TO END. The condition is
# two-sided: the runner (`training/evaluation/evaluate.py`) must be able to produce
# a prediction for that type AND the backend must be able to score that prediction.
EVALUABLE_TASK_TYPES = frozenset(
    {
        str(TaskType.TEXT_CLASSIFICATION),
        str(TaskType.ASR),
        str(TaskType.LLM_SFT),
    }
)

# Every type that cannot be run and the REASON. Previously `evaluate.py` silently
# sent every type it did not know to `evaluate_llm`; on a dataset without a chat
# field this stopped with `apply_chat_template([])` -> IndexError.
# The user saw a generic "failed". Suite creation now rejects it WITH THE
# REASON.
UNSUPPORTED_EVAL_REASONS: dict[str, str] = {
    str(TaskType.LLM_PREFERENCE): (
        "Preference data (prompt/chosen/rejected) does not give a single reference "
        "answer; generation-based scoring does not fit this data."
    ),
    str(TaskType.LLM_PRETRAIN): (
        "Raw text has no prompt/answer split. The quality of continued pretraining is "
        "measured with perplexity; the training run's own metrics provide it."
    ),
    str(TaskType.TOKEN_CLASSIFICATION): (
        "This needs per-token label alignment; the runner has no such path."
    ),
    str(TaskType.IMAGE_CLASSIFICATION): "The evaluation pipeline has no image runner.",
    str(TaskType.TABULAR_CLASSIFICATION): "The evaluation pipeline has no tabular runner.",
    str(TaskType.RERANKING): (
        "Reranking quality is measured on the Retrieval page (query set + nDCG/MRR)."
    ),
    str(TaskType.EMBEDDING): (
        "Embedding quality is measured on the Retrieval page. The runner does not "
        "produce the prediction format the scorer here expects."
    ),
    str(TaskType.AUDIO_CLASSIFICATION): (
        "The scorer is ready, but the runner has no audio classification path; a "
        "classifier that looks for a text field cannot read an audio manifest."
    ),
}


def assert_evaluable(task_type: str) -> None:
    """Can evaluation run for this task type? If not, it says WHY."""
    if task_type in EVALUABLE_TASK_TYPES:
        return
    reason = UNSUPPORTED_EVAL_REASONS.get(task_type)
    if reason is not None:
        raise ValidationError(
            f"Evaluation cannot run for the '{task_type}' task type. {reason}",
            code="task_type_not_evaluable",
            detail={
                "task_type": task_type,
                "evaluable": sorted(EVALUABLE_TASK_TYPES),
            },
        )
    # Neither a supported nor a known type: `task_type` was free text and a value
    # like "muz-siniflandirma" was accepted.
    raise ValidationError(
        f"'{task_type}' is not a known task type.",
        code="unknown_task_type",
        detail={
            "task_type": task_type,
            "known": sorted(str(t) for t in TaskType),
            "evaluable": sorted(EVALUABLE_TASK_TYPES),
        },
    )


def assert_judge_config(task_type: str, metric_config: dict[str, Any]) -> None:
    """With the judge on, its configuration must be CONSISTENT.

    The judge is meaningful only for generative tasks: classification already has
    right/wrong, and a rubric score would be NOISE, not an addition.
    """
    raw = metric_config.get("judge")
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return
    if task_type != str(TaskType.LLM_SFT):
        raise ValidationError(
            f"LLM-as-judge is only used for the '{TaskType.LLM_SFT}' task; "
            f"for '{task_type}' right/wrong is already measured.",
            code="judge_task_unsupported",
        )
    if not raw.get("model_ref") and not raw.get("base_model_id"):
        raise ValidationError(
            "LLM-as-judge is on but no judge model was selected "
            "(judge.base_model_id or judge.model_ref).",
            code="judge_model_required",
        )
    # Rubric and scale validation in one place: `judge.resolve`.
    judge.resolve({**metric_config, "judge": {**raw}}, model_ref="validation")


DEFAULT_EVAL_SPLIT = "test"


def eval_split(metric_config: dict[str, Any] | None) -> str:
    """The split the suite measures; the SAME source as the value sent to the runner."""
    return str((metric_config or {}).get("split") or DEFAULT_EVAL_SPLIT)


async def assert_split_available(
    session: AsyncSession, dataset_version_id: uuid.UUID, metric_config: dict[str, Any]
) -> None:
    """Whether the requested split EXISTS in the dataset and is NOT EMPTY.

    Previously the runner SILENTLY replaced a split that did not exist (`holdout`)
    or an empty `test` split with validation, and if that was missing too, with
    TRAIN: training data could be measured and reported as a "test result". If the
    split counts are known from the validation pipeline, the error is given AT
    CLICK TIME; if not, the runner applies the same rule and stops the run.
    """
    from app.models.dataset import DatasetVersion

    version = (
        await session.execute(select(DatasetVersion).where(DatasetVersion.id == dataset_version_id))
    ).scalar_one_or_none()
    counts = dataset_facts.split_counts(version)
    if not counts:
        return
    split = eval_split(metric_config)
    if counts.get(split, 0) > 0:
        return
    available = {name: count for name, count in counts.items() if count > 0}
    listing = ", ".join(f"{name} ({count})" for name, count in sorted(available.items()))
    raise ValidationError(
        f"The dataset has no '{split}' split, or it is empty. Available splits: "
        f"{listing or 'none'}. Evaluation does not SILENTLY fall back to another split; "
        "choose an available split with metric_config.split.",
        code="split_not_found",
        detail={"split": split, "available": available},
    )


# Run settings the evaluation script reads (training/evaluation/evaluate.py).
RUN_SETTING_FIELDS: tuple[str, ...] = (
    "seed",
    "max_seq_length",
    "per_device_batch_size",
    "max_samples",
    "generation_max_new_tokens",
    "subgroup_field",
)


def run_settings(metric_config: dict[str, Any]) -> dict[str, Any]:
    """The suite's run settings, filled with defaults and validated.

    An invalid value (e.g. batch 0) is rejected with 422 when the suite is created;
    during the run the script does not silently fall back to its own default, the
    effective value is written.
    """
    from pydantic import ValidationError as PydanticValidationError

    from app.templates.evaluation_only import EvaluationOnlyConfig

    given = {key: metric_config[key] for key in RUN_SETTING_FIELDS if key in metric_config}
    try:
        parsed = EvaluationOnlyConfig.model_validate(given)
    except PydanticValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first.get("loc", ())) or "metric_config"
        raise ValidationError(
            f"metric_config.{field}: {first.get('msg', 'invalid value')}",
            code="metric_config_invalid",
            detail={"field": field},
        ) from exc
    return parsed.model_dump(include=set(RUN_SETTING_FIELDS))


async def create_suite(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    name: str,
    description: str | None,
    task_type: str,
    modality: str,
    dataset_version_id: uuid.UUID,
    metric_config: dict[str, Any],
    is_gold: bool,
    user_id: uuid.UUID,
) -> EvaluationSuite:
    assert_evaluable(task_type)
    # The judge configuration is validated WHEN THE SUITE IS CREATED. If left to run
    # time, the user would only see the error after the model has loaded.
    assert_judge_config(task_type, metric_config)
    run_settings(metric_config)
    await assert_split_available(session, dataset_version_id, metric_config)
    existing = (
        await session.execute(
            select(EvaluationSuite).where(
                EvaluationSuite.project_id == project_id, EvaluationSuite.name == name
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise ConflictError(
            "A suite with the same name already exists in this project.",
            code="suite_name_taken",
        )

    suite = EvaluationSuite(
        project_id=project_id,
        name=name,
        description=description,
        task_type=task_type,
        modality=modality,
        dataset_version_id=dataset_version_id,
        metric_config_json=metric_config,
        is_gold=False,
        created_by_id=user_id,
    )
    session.add(suite)
    await session.flush()
    if is_gold:
        from app.services.registry import set_gold_suite

        await set_gold_suite(session, suite, is_gold=True)
    return suite


# Evaluation default: the precision the model is SERVED in. The session (vLLM,
# transformers), merged safetensors and the GGUF adapter attach to a bf16 base;
# the measurement is done the same way. Previously the base was loaded in 4-bit on
# CUDA ("same as training"): a QLoRA adapter got 1.000 ROUGE-L on the 4-bit base and
# 0.470 on the served bf16 base, and the promotion gate saw 1.000 (live, 2026-10-09).
# The user's EXPLICIT choice is not changed; if memory is not enough it falls back to
# 4-bit and that is written to the record with the reason.
SERVED_QUANTIZATION = "none"
QUANTIZED_FALLBACK = "4bit-nf4"
AUTO_QUANTIZATION = "auto"
# Task types evaluated at the served precision (only the LLM path can load the base
# quantized; classification and ASR are full precision anyway).
PRECISION_TASKS = frozenset({str(TaskType.LLM_SFT)})
# Generation headroom (KV, activations) and the CUDA context on top of the bf16 weights.
EVAL_WEIGHT_OVERHEAD = 1.2
EVAL_RUNTIME_MB = 1024
BF16_BYTES_PER_PARAM = 2


def resolve_precision(
    config: dict[str, Any],
    node: Any | None,
    *,
    task_type: str,
    param_count: int | None = None,
    capacity_mb: int | None = None,
    trained_quantization: str | None = None,
) -> dict[str, Any]:
    """Precision of the measurement and the reason; written to the run
    (`target_json.precision`).

    `reason`: explicit (the suite's explicit choice), served (served bf16), too_large
    (bf16 does not fit on this card, 4-bit), no_bitsandbytes, not_applicable.
    """
    base = {"trained_quantization": trained_quantization}
    explicit = config.get("quantization")
    if explicit and explicit != AUTO_QUANTIZATION:
        return {**base, "quantization": str(explicit), "reason": "explicit"}
    if task_type not in PRECISION_TASKS:
        return {**base, "quantization": SERVED_QUANTIZATION, "reason": "not_applicable"}
    if not nodes.supports_bitsandbytes(node):
        return {**base, "quantization": SERVED_QUANTIZATION, "reason": "no_bitsandbytes"}
    required_mb = (
        round(param_count * BF16_BYTES_PER_PARAM / 2**20 * EVAL_WEIGHT_OVERHEAD + EVAL_RUNTIME_MB)
        if param_count
        else None
    )
    if required_mb is not None and capacity_mb and required_mb > capacity_mb:
        return {
            **base,
            "quantization": QUANTIZED_FALLBACK,
            "reason": "too_large",
            "required_mb": required_mb,
            "capacity_mb": capacity_mb,
        }
    return {
        **base,
        "quantization": SERVED_QUANTIZATION,
        "reason": "served",
        "required_mb": required_mb,
        "capacity_mb": capacity_mb,
    }


def measured_precision(run: EvaluationRun, suite: EvaluationSuite | None = None) -> str | None:
    """The run's measurement precision (`none`, `4bit-nf4`...); None if unknown.

    The record did not exist before 2026-10-09. Those runs were measured with the
    suite's explicit choice or (without a choice) with the node-based default; if
    there is an explicit choice it was used, otherwise the precision cannot be
    assumed without knowing the node.
    """
    precision = (run.results_json or {}).get("precision") or (run.target_json or {}).get(
        "precision"
    )
    if isinstance(precision, dict) and precision.get("quantization"):
        return str(precision["quantization"])
    explicit = (suite.metric_config_json or {}).get("quantization") if suite else None
    if explicit and explicit != AUTO_QUANTIZATION:
        return str(explicit)
    return None


def precision_mismatch(
    suite: EvaluationSuite, candidate: EvaluationRun, other: EvaluationRun
) -> dict[str, str | None] | None:
    """Whether two runs were measured with different precision (on the LLM path);
    if so, both.

    A QLoRA adapter measured on a 4-bit base can come out much higher than on a bf16
    base (live: 1.000 / 0.470); comparing the two says nothing about the served
    models.
    """
    if suite.task_type not in PRECISION_TASKS:
        return None
    left, right = measured_precision(candidate, suite), measured_precision(other, suite)
    if left == right:
        return None
    return {"candidate": left, "other": right}


async def assert_quantization_runnable(session: AsyncSession, config: dict[str, Any]) -> None:
    """If the user EXPLICITLY chose a setting that needs bitsandbytes and it cannot
    run on this machine, it is said HERE instead of queueing.

    The training preflight did this check; the evaluation path did not have it at
    all. The result: the job entered the queue, failed with `PackageNotFoundError`
    while loading the model, and the user saw a generic "failed" message.
    """
    if not config.get("quantization") or config.get("quantization") == AUTO_QUANTIZATION:
        # The default is resolved per node anyway; there is nothing to block.
        return
    fields = nodes.needs_bitsandbytes(config)
    if not fields:
        return
    node = await nodes.current_node(session)
    if nodes.supports_bitsandbytes(node):
        return
    backend = getattr(node, "backend", None) or "unknown"
    raise ConflictError(
        f"bitsandbytes depends on CUDA kernels; this machine has the '{backend}' "
        f"backend. Set the evaluation suite's quantization to 'none'.",
        code="bitsandbytes_unavailable",
    )


async def assert_weights_present(session: AsyncSession, version: ModelVersion) -> None:
    """Whether the checkpoint is both LINKED and STILL EXISTS.

    `assert_has_weights` only checks that the link exists. But the checkpoint may
    have been DELETED (disk cleanup, retention policy): the link stays, the object
    is gone. Then the run is queued, the container starts, the model cannot be
    downloaded, and only there does it stop.

    This happened live: an evaluation was started after a disk cleanup, the
    checkpoint was gone and the error only surfaced in the runner. There is no need
    to make the user wait - a deleted checkpoint can be seen AT CLICK TIME.
    """
    assert_has_weights(version)
    checkpoint = (
        await session.execute(
            select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
        )
    ).scalar_one_or_none()
    if checkpoint is None or checkpoint.deleted_at is not None:
        raise ConflictError(
            "This version's checkpoint was deleted; there are no weights to evaluate. "
            "Re-run the source training.",
            code="checkpoint_deleted",
        )


def assert_has_weights(version: ModelVersion) -> None:
    """Whether the version has WEIGHTS that can be measured.

    If a version without a checkpoint is evaluated, the runner has nothing to
    download. The old behaviour was a disaster: `evaluate.py` silently fell back
    to the BASE MODEL and reported the result as if it were the fine-tuned model's.
    It really happened - training said `eval/accuracy 0.5366` while evaluation said
    `accuracy 0.0` and every prediction came out as `LABEL_1`; a never-trained head
    had been measured.

    Rejecting it AT CLICK TIME, without queueing the run, is right: better to
    produce nothing than to produce a wrong number and present it to the user.
    """
    if version.source_checkpoint_id is None:
        raise ConflictError(
            "No checkpoint is linked to this model version; there are no weights to "
            "evaluate. The source run may not have produced a checkpoint (training "
            "finished without writing one) or the checkpoint may have been deleted. "
            "Run the training again or restore the checkpoint.",
            code="version_without_checkpoint",
        )


# Identity of the judge session in the evaluation record (`target_json`).
JUDGE_SESSION_KEY = "judge_session"


async def resolve_judge_session(
    session: AsyncSession,
    suite: EvaluationSuite,
    judge_session_id: uuid.UUID | None,
    *,
    target_session_id: uuid.UUID | None = None,
) -> dict[str, Any] | None:
    """The inference session the judge runs on; if not given, the judge is loaded in
    the container.

    The session must serve the suite's judge model, be ready and generate text. A
    judge cataloged only for inference (a model transformers cannot load in bf16,
    such as NVFP4) cannot run without a session: the container cannot load it and
    the run would fail after the model was downloaded.
    """
    from app.models.inference import InferenceSession
    from app.services import inference

    found = (suite.metric_config_json or {}).get("judge")
    raw: dict[str, Any] = found if isinstance(found, dict) else {}
    enabled = bool(raw.get("enabled"))
    judge_base: BaseModelCatalog | None = None
    if enabled and raw.get("base_model_id"):
        judge_base = await session.get(BaseModelCatalog, uuid.UUID(str(raw["base_model_id"])))
    if judge_session_id is None:
        tasks = set((judge_base.task_types if judge_base else None) or [])
        if (
            judge_base is not None
            and inference.INFERENCE_ONLY_TASK in tasks
            and not (tasks & inference.CAUSAL_TASKS)
        ):
            raise ValidationError(
                f"The judge '{judge_base.display_name}' only runs in an inference session; "
                "open a session with this model and choose it as the judge session.",
                code="judge_session_required",
                detail={"judge_model": judge_base.hf_id},
            )
        return None
    if not enabled:
        raise ValidationError(
            "This suite's judge is off; a judge session cannot be given.",
            code="judge_session_without_judge",
        )
    if target_session_id is not None and judge_session_id == target_session_id:
        raise ValidationError(
            "The measured session cannot be its own judge; choose a separate session for "
            "the judge.",
            code="judge_session_is_target",
        )
    record = await session.get(InferenceSession, judge_session_id)
    if record is None:
        raise NotFoundError("Judge session not found.", code="judge_session_not_found")
    if record.project_id != suite.project_id:
        raise ValidationError(
            "The judge session and the evaluation suite must be in the same project.",
            code="judge_session_project_mismatch",
        )
    inference.require_ready(record)
    inference.require_engine(record, pooling=False)
    model_ref = raw.get("model_ref")
    serves_judge = (
        record.base_model_id is not None
        and judge_base is not None
        and record.base_model_id == judge_base.id
    ) or (
        bool(model_ref)
        and record.model_version_id is None
        and (record.source_json or {}).get("base_model_ref") == model_ref
    )
    if not serves_judge:
        raise ValidationError(
            "The judge session does not serve the suite's judge model; choose a session "
            "opened with the same base model.",
            code="judge_session_model_mismatch",
            detail={
                "judge_model": judge_base.hf_id if judge_base else model_ref,
                "session_model": (record.source_json or {}).get("label"),
            },
        )
    return {
        "session_id": str(record.id),
        "name": record.name,
        "engine": record.engine,
        "served_model_name": record.served_model_name,
        "quantization": (record.config_json or {}).get("quantization"),
    }


async def create_evaluation_run(
    session: AsyncSession,
    *,
    suite: EvaluationSuite,
    model_version_id: uuid.UUID | None,
    checkpoint_id: uuid.UUID | None,
    baseline_kind: str,
    user_id: uuid.UUID,
    inference_session_id: uuid.UUID | None = None,
    judge_session_id: uuid.UUID | None = None,
) -> EvaluationRun:
    judge_session = await resolve_judge_session(
        session, suite, judge_session_id, target_session_id=inference_session_id
    )
    run = await _create_target_run(
        session,
        suite=suite,
        model_version_id=model_version_id,
        checkpoint_id=checkpoint_id,
        baseline_kind=baseline_kind,
        user_id=user_id,
        inference_session_id=inference_session_id,
    )
    if judge_session is not None:
        run.target_json = {**(run.target_json or {}), JUDGE_SESSION_KEY: judge_session}
        await session.flush()
    return run


async def _create_target_run(
    session: AsyncSession,
    *,
    suite: EvaluationSuite,
    model_version_id: uuid.UUID | None,
    checkpoint_id: uuid.UUID | None,
    baseline_kind: str,
    user_id: uuid.UUID,
    inference_session_id: uuid.UUID | None,
) -> EvaluationRun:
    if inference_session_id is not None:
        return await _create_session_run(
            session,
            suite=suite,
            inference_session_id=inference_session_id,
            baseline_kind=baseline_kind,
            user_id=user_id,
            other_target=model_version_id is not None or checkpoint_id is not None,
        )
    if model_version_id is None and checkpoint_id is None:
        raise ValidationError("Select a model version or a checkpoint.", code="target_required")
    # The mock provider cannot load a real model and produce predictions; the
    # evaluation result is not made up (Section 0.2 / 6.6).
    if settings.compute_provider == "mock":
        raise ConflictError(
            "Evaluation needs a real compute provider. Run with COMPUTE_PROVIDER=local-docker.",
            code="evaluation_requires_real_runner",
        )

    await assert_quantization_runnable(session, suite.metric_config_json or {})
    # The suite may have been created before this check; the run follows the same rule.
    await assert_split_available(session, suite.dataset_version_id, suite.metric_config_json or {})

    is_mock = False
    if model_version_id is not None:
        version = (
            await session.execute(select(ModelVersion).where(ModelVersion.id == model_version_id))
        ).scalar_one_or_none()
        if version is None:
            raise NotFoundError("Model version not found.")
        await assert_weights_present(session, version)
        is_mock = version.is_mock

    run = EvaluationRun(
        suite_id=suite.id,
        project_id=suite.project_id,
        model_version_id=model_version_id,
        checkpoint_id=checkpoint_id,
        status=str(EvaluationStatus.QUEUED),
        baseline_kind=baseline_kind,
        is_mock=is_mock,
        created_by_id=user_id,
    )
    session.add(run)
    await session.flush()
    return run


# Only generation-based tasks on a session target: the predictions come from the
# session's OpenAI-compatible endpoint.
SESSION_EVALUABLE_TASKS = frozenset({"llm-sft"})


async def _create_session_run(
    session: AsyncSession,
    *,
    suite: EvaluationSuite,
    inference_session_id: uuid.UUID,
    baseline_kind: str,
    user_id: uuid.UUID,
    other_target: bool,
) -> EvaluationRun:
    """Evaluation whose target is an inference session.

    The predictions are produced from the session's endpoint (e.g. comparing NVFP4
    with BF16 on the same suite). The loss of the response tokens is NOT MEASURED on
    this path: the endpoint does not return logits. With the judge on it works the
    same with the local judge model.
    """
    from app.models.inference import InferenceSession
    from app.services import inference

    if other_target:
        raise ValidationError(
            "A model version or checkpoint cannot be given together with a session target.",
            code="target_ambiguous",
        )
    if suite.task_type not in SESSION_EVALUABLE_TASKS:
        raise ValidationError(
            f"A session target is only measured for generation tasks "
            f"({', '.join(sorted(SESSION_EVALUABLE_TASKS))}); this suite is "
            f"'{suite.task_type}'.",
            code="session_target_task",
            detail={"task_type": suite.task_type},
        )
    record = await session.get(InferenceSession, inference_session_id)
    if record is None:
        raise NotFoundError("Inference session not found.", code="inference_session_not_found")
    if record.project_id != suite.project_id:
        raise ValidationError(
            "The session and the evaluation suite must be in the same project.",
            code="target_project_mismatch",
        )
    inference.require_ready(record)
    inference.require_engine(record, pooling=False)
    await assert_split_available(session, suite.dataset_version_id, suite.metric_config_json or {})
    run = EvaluationRun(
        suite_id=suite.id,
        project_id=suite.project_id,
        inference_session_id=record.id,
        target_json={"kind": "inference_session", **inference.snapshot(record)},
        status=str(EvaluationStatus.QUEUED),
        baseline_kind=baseline_kind,
        is_mock=False,
        created_by_id=user_id,
    )
    session.add(run)
    await session.flush()
    return run


def session_target_label(run: EvaluationRun) -> str | None:
    """Readable name of a session-target run: "session name · model"."""
    target = run.target_json or {}
    if target.get("kind") != "inference_session":
        return None
    label = (target.get("source") or {}).get("label")
    return f"{target.get('name')} · {label}" if label else str(target.get("name"))


async def list_runs(
    session: AsyncSession,
    *,
    project_id: uuid.UUID | None,
    suite_id: uuid.UUID | None,
    model_version_id: uuid.UUID | None,
    limit: int,
    offset: int,
    project_ids: list[uuid.UUID] | None = None,
) -> tuple[list[EvaluationRun], int]:
    stmt = select(EvaluationRun)
    count_stmt = select(func.count(EvaluationRun.id))
    # Access scope (None = no narrowing, admin only).
    if project_ids is not None:
        stmt = stmt.where(EvaluationRun.project_id.in_(project_ids))
        count_stmt = count_stmt.where(EvaluationRun.project_id.in_(project_ids))
    for column, value in (
        (EvaluationRun.project_id, project_id),
        (EvaluationRun.suite_id, suite_id),
        (EvaluationRun.model_version_id, model_version_id),
    ):
        if value is not None:
            stmt = stmt.where(column == value)
            count_stmt = count_stmt.where(column == value)
    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (
        await session.execute(
            stmt.order_by(EvaluationRun.created_at.desc()).limit(limit).offset(offset)
        )
    ).scalars()
    return list(rows), total


async def model_name_for_version(session: AsyncSession, version_id: uuid.UUID) -> str | None:
    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        return None
    model = (
        await session.execute(
            select(FineTunedModel).where(FineTunedModel.id == version.fine_tuned_model_id)
        )
    ).scalar_one()
    return f"{model.name} v{version.version_no}"


# --- Suite deletion -----------------------------------------------------------

ACTIVE_RUN_STATUSES = (str(EvaluationStatus.QUEUED), str(EvaluationStatus.RUNNING))


async def suite_run_counts(
    session: AsyncSession, suite_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, int]:
    if not suite_ids:
        return {}
    rows = await session.execute(
        select(EvaluationRun.suite_id, func.count(EvaluationRun.id))
        .where(EvaluationRun.suite_id.in_(list(suite_ids)))
        .group_by(EvaluationRun.suite_id)
    )
    return {suite_id: int(count) for suite_id, count in rows.all()}


async def delete_suite(session: AsyncSession, suite: EvaluationSuite) -> dict[str, int]:
    """PERMANENTLY deletes the suite, its runs, metrics and run files.

    - A gold suite is not deleted: the promotion gate looks at it; the gold mark
      must be removed first (or another suite made gold). Deleting it silently
      would close the gate.
    - A suite with a queued/running evaluation is not deleted (deleting the record
      while the container writes leaves a partial file and an orphan job).
    - The runs' prediction and judge files (`evaluations/<run>/`) are deleted.
      Labeling projects keep a pointer to the source run; that pointer is cleared.
    - The suite's dataset version is NOT DELETED (the dataset is deleted
      separately; it can be deleted since it is no longer tied to this suite).
    """
    if suite.is_gold:
        raise ConflictError(
            "A gold suite cannot be deleted: the promotion gate looks at it. Remove the "
            "gold mark first or make another suite gold.",
            code="suite_is_gold",
        )
    runs = list(
        (
            await session.execute(select(EvaluationRun).where(EvaluationRun.suite_id == suite.id))
        ).scalars()
    )
    active = [run for run in runs if run.status in ACTIVE_RUN_STATUSES]
    if active:
        raise ConflictError(
            f"{len(active)} evaluations with this suite are queued or running; wait for "
            "them to finish or cancel them.",
            code="suite_runs_active",
            detail={"active_runs": len(active)},
        )
    removed_objects = 0
    for run in runs:
        removed_objects += await storage.delete_prefix(
            settings.s3_bucket_artifacts, f"evaluations/{run.id}/"
        )
    # Runs and metrics go with a database cascade (ON DELETE CASCADE).
    await session.delete(suite)
    await session.flush()
    return {"runs_deleted": len(runs), "objects_deleted": removed_objects}
