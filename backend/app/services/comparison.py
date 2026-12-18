"""Run comparison: "is this difference real?"

Why this module exists
----------------------
The comparison screen put the in-training metrics of two runs side by side:
`eval/f1_macro 0.8412` vs. `0.8390`. You could see which one was higher; you
could not see whether the difference was larger than the measurement
uncertainty. In a 51-sample evaluation this difference is noise, but the
screen presented it as the "winner".

Three decisions, in order
-------------------------
1. **Are they comparable?** Two results are compared directly only if they
   were measured on the SAME set version and the SAME split. Otherwise the
   verdict is `not_comparable` and NO winner is named.
2. **Is there an interval?** A number without a confidence interval is a
   number of unknown uncertainty. Verdict `no_interval`.
3. **Do the intervals overlap?** If they do not, the difference can be told
   apart with this data (`distinguishable`) and only then is a winner named.
   If they overlap, `indistinguishable`.

Overlap is a CONSERVATIVE criterion: two 95% intervals not overlapping means
the difference is significant at roughly p < 0.006. Overlapping, however, does
not prove that there is NO difference; it only says it cannot be told apart
with this data. The UI does not mix the two up: it says "cannot be told
apart", not "no difference".
"""

from __future__ import annotations

from typing import Any

NOT_COMPARABLE = "not_comparable"
NO_INTERVAL = "no_interval"
DISTINGUISHABLE = "distinguishable"
INDISTINGUISHABLE = "indistinguishable"
BASELINE = "baseline"


def intervals_overlap(left: Any, right: Any) -> bool | None:
    """Do two intervals intersect? None if either is missing.

    The promotion gate and the comparison screen use the SAME definition; with
    two separate "do they overlap" calculations, two screens could give
    different verdicts for the same two results.
    """
    if not (
        isinstance(left, list | tuple)
        and isinstance(right, list | tuple)
        and len(left) == len(right) == 2
    ):
        return None
    return not (float(left[0]) > float(right[1]) or float(right[0]) > float(left[1]))


def lower_is_better(metric: str) -> bool:
    from app.services.metric_semantics import lower_is_better as _lower

    return _lower(metric)


def evidence_line(results: dict[str, Any], metric: str) -> dict[str, Any] | None:
    lines = ((results.get("evidence") or {}).get("lines")) or {}
    line = lines.get(metric)
    return line if isinstance(line, dict) else None


def compare_metric(
    baseline: dict[str, Any] | None,
    candidate: dict[str, Any] | None,
    metric: str,
) -> dict[str, Any]:
    """Verdict between the candidate and the reference run on a single metric.

    `baseline` and `candidate` are each an evaluation result
    (`results_json`). Without an evidence row the verdict is `no_interval`.
    """
    left = evidence_line(baseline or {}, metric)
    right = evidence_line(candidate or {}, metric)
    result: dict[str, Any] = {"metric": metric}
    if left is None or right is None:
        result["verdict"] = NO_INTERVAL
        return result

    result.update(
        {
            "baseline_value": left.get("value"),
            "candidate_value": right.get("value"),
            "difference": round(float(right["value"]) - float(left["value"]), 6),
            "baseline_ci": left.get("ci"),
            "candidate_ci": right.get("ci"),
        }
    )

    same_suite = left.get("suite_version") and left.get("suite_version") == right.get(
        "suite_version"
    )
    same_split = left.get("split_hash") and left.get("split_hash") == right.get("split_hash")
    if not (same_suite and same_split):
        result["verdict"] = NOT_COMPARABLE
        result["reason"] = (
            "Different suite version" if not same_suite else "Different split"
        ) + ": the two numbers were not measured on the same thing."
        return result

    overlap = intervals_overlap(left.get("ci"), right.get("ci"))
    if overlap is None:
        result["verdict"] = NO_INTERVAL
        return result
    result["intervals_overlap"] = overlap
    if overlap:
        result["verdict"] = INDISTINGUISHABLE
        return result

    result["verdict"] = DISTINGUISHABLE
    better = (
        float(right["value"]) < float(left["value"])
        if lower_is_better(metric)
        else float(right["value"]) > float(left["value"])
    )
    result["candidate_better"] = better
    return result


def pick_common_evaluations(
    candidates: dict[str, list[dict[str, Any]]],
) -> tuple[str | None, dict[str, dict[str, Any] | None]]:
    """For each run, the evaluation on the set version common to ALL runs.

    `candidates`: run id -> that run's completed evaluations
    (newest first), each carrying `suite_version`.

    If there is a common version, the newest common version is chosen.
    Otherwise each run's newest evaluation is returned and the comparison
    will give a `not_comparable` verdict anyway - instead of silently
    putting different things side by side.
    """
    # A run that was never evaluated does NOT TAKE PART in the intersection. If it
    # did, a single unevaluated run would also erase the others' common version -
    # exactly this was seen in live verification: two runs were on the same set,
    # the third was not evaluated and the screen said "no common version".
    versions_per_run = [
        versions
        for versions in (
            {e["suite_version"] for e in evaluations if e.get("suite_version")}
            for evaluations in candidates.values()
        )
        if versions
    ]
    common = set.intersection(*versions_per_run) if versions_per_run else set()
    if common:
        # Newest common version: the one seen most recently in any run.
        latest = None
        latest_time = ""
        for evaluations in candidates.values():
            for evaluation in evaluations:
                version = evaluation.get("suite_version")
                finished = str(evaluation.get("finished_at") or "")
                if version in common and finished > latest_time:
                    latest, latest_time = version, finished
        chosen = {
            run_id: next((e for e in evaluations if e.get("suite_version") == latest), None)
            for run_id, evaluations in candidates.items()
        }
        return latest, chosen
    return None, {
        run_id: (evaluations[0] if evaluations else None)
        for run_id, evaluations in candidates.items()
    }


async def build(
    session: Any, job_ids: list[Any], *, baseline_job_id: Any | None = None
) -> dict[str, Any]:
    """The whole comparison screen: data identity, common evaluation, verdicts."""
    from sqlalchemy import or_, select

    from app.models.dataset import DatasetVersion
    from app.models.evaluation import EvaluationRun, EvaluationSuite
    from app.models.model import ModelVersion
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun

    runs: list[dict[str, Any]] = []
    evaluations: dict[str, list[dict[str, Any]]] = {}
    results_by_eval: dict[str, dict[str, Any]] = {}

    for job_id in job_ids:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one_or_none()
        if job is None:
            continue
        run = (
            await session.execute(
                select(TrainingRun)
                .where(TrainingRun.job_id == job.id)
                .order_by(TrainingRun.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

        dataset_block = dict((run.repro_json or {}).get("dataset") or {}) if run else {}
        content_hash = dataset_block.get("content_hash")
        split_hash = dataset_block.get("split_hash")
        if (not content_hash or not split_hash) and job.dataset_version_id:
            # Runs that failed before the repro package was written: the data
            # identity is read from the version record.
            version = (
                await session.execute(
                    select(DatasetVersion).where(DatasetVersion.id == job.dataset_version_id)
                )
            ).scalar_one_or_none()
            if version is not None:
                content_hash = content_hash or version.content_hash
                split_hash = split_hash or version.split_hash

        found: list[dict[str, Any]] = []
        if run is not None:
            checkpoint_ids = select(Checkpoint.id).where(Checkpoint.run_id == run.id)
            version_ids = select(ModelVersion.id).where(ModelVersion.source_run_id == run.id)
            rows = (
                await session.execute(
                    select(EvaluationRun, EvaluationSuite)
                    .join(EvaluationSuite, EvaluationSuite.id == EvaluationRun.suite_id)
                    .where(
                        EvaluationRun.status == "completed",
                        or_(
                            EvaluationRun.checkpoint_id.in_(checkpoint_ids),
                            EvaluationRun.model_version_id.in_(version_ids),
                        ),
                    )
                    .order_by(EvaluationRun.finished_at.desc())
                )
            ).all()
            for evaluation, suite in rows:
                evidence = (evaluation.results_json or {}).get("evidence") or {}
                context = evidence.get("context") or {}
                found.append(
                    {
                        "eval_run_id": str(evaluation.id),
                        "suite_id": str(suite.id),
                        "suite_name": suite.name,
                        "suite_version": context.get("suite_version"),
                        "is_mock": evaluation.is_mock,
                        "finished_at": (
                            evaluation.finished_at.isoformat() if evaluation.finished_at else None
                        ),
                    }
                )
                results_by_eval[str(evaluation.id)] = dict(evaluation.results_json or {})
        evaluations[str(job.id)] = found
        runs.append(
            {
                "job_id": str(job.id),
                "name": job.name,
                "run_id": str(run.id) if run else None,
                "content_hash": content_hash,
                "split_hash": split_hash,
                "is_mock": job.is_mock,
            }
        )

    suite_version, chosen = pick_common_evaluations(evaluations)
    for entry in runs:
        entry["evaluation"] = chosen.get(entry["job_id"])

    baseline_id = str(baseline_job_id) if baseline_job_id else (runs[0]["job_id"] if runs else None)
    if baseline_id not in {entry["job_id"] for entry in runs}:
        baseline_id = runs[0]["job_id"] if runs else None

    def results_for(job_id: str) -> dict[str, Any] | None:
        evaluation = chosen.get(job_id)
        return results_by_eval.get(evaluation["eval_run_id"]) if evaluation else None

    baseline_results = results_for(baseline_id) if baseline_id else None
    metric_keys: set[str] = set()
    for entry in runs:
        results = results_for(entry["job_id"]) or {}
        metric_keys.update(((results.get("evidence") or {}).get("lines") or {}).keys())

    metrics = []
    summary: dict[str, int] = {}
    for key in sorted(metric_keys):
        cells = []
        for entry in runs:
            candidate_results = results_for(entry["job_id"])
            line = evidence_line(candidate_results or {}, key)
            cell: dict[str, Any] = {
                "job_id": entry["job_id"],
                "value": line.get("value") if line else None,
                "ci": line.get("ci") if line else None,
                "sample_count": line.get("sample_count") if line else None,
            }
            if entry["job_id"] == baseline_id:
                cell["verdict"] = BASELINE
            else:
                verdict = compare_metric(baseline_results, candidate_results, key)
                cell.update(
                    {
                        "verdict": verdict["verdict"],
                        "candidate_better": verdict.get("candidate_better"),
                        "difference": verdict.get("difference"),
                        "reason": verdict.get("reason"),
                    }
                )
                summary[verdict["verdict"]] = summary.get(verdict["verdict"], 0) + 1
            cells.append(cell)
        metrics.append({"metric": key, "lower_is_better": lower_is_better(key), "cells": cells})

    hashes = {(r["content_hash"], r["split_hash"]) for r in runs}
    known = all(r["content_hash"] and r["split_hash"] for r in runs)
    return {
        "baseline_job_id": baseline_id,
        "suite_version": suite_version,
        "same_data": known and len({r["content_hash"] for r in runs}) == 1,
        "same_split": known and len(hashes) == 1,
        "runs": runs,
        "metrics": metrics,
        "summary": summary,
    }
