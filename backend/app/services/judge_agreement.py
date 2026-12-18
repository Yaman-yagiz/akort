"""Agreement between the judge and a HUMAN reference.

Why this module exists
----------------------
Until now the judge's validity rested only on its OWN internal
consistency: determinism, score distribution, readability, position
bias. All are necessary, none is sufficient. A judge can be consistent,
unbiased and readable and still be WRONG - consistently
wrong.

Only an external yardstick can tell this. Here that yardstick is the
score a human gives to the same samples.

The two sides must be INDEPENDENT
---------------------------------
The labeler does NOT SEE the judge's score. If they did, their score would
anchor on it and kappa would measure INFLUENCE, not agreement. So the task
payload (`_task_payload`) does not carry the judge score; the scores are
read separately from the predictions file when kappa is computed.

Why Cohen's kappa, why weighted
-------------------------------
Raw matching ignores that the two sides may give the same score by
chance. On a 1-5 scale even blind guessing gives a notable match.
Kappa removes the part due to chance.

It is weighted because the scale is ORDINAL: saying 5 instead of 4
is not the same disagreement as saying 5 instead of 1. Unweighted kappa
counts both as "no match" and makes the real agreement on rubric scores
look worse than it is.
"""

from __future__ import annotations

import random
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, ValidationError
from app.core.logging import get_logger
from app.models.enums import LabelTaskKind
from app.models.evaluation import EvaluationRun, EvaluationSuite
from app.models.labeling import LabelAnnotation, LabelProject, LabelTask
from app.services import agreement, labeling
from app.services import evaluation as evaluation_service

log = get_logger(__name__)

# Default size of the reference set. Kappa itself is noise with few
# samples (see agreement.MIN_ITEMS); but each sample is a human
# minute. 50 is a defensible middle point between the two.
DEFAULT_SAMPLE_SIZE = 50

# Sampling seed. Fixed on purpose: if a reference set is generated twice
# from the same evaluation, the SAME samples are picked and the two kappas
# are comparable.
DEFAULT_SEED = 42

DEFAULT_GUIDELINE = """# Judge reference set - labeling guideline

Each task in this set has a **question**, an **expected answer** and an
**answer** the model gave. The task is to score the model's answer against
the given criterion.

## How to score

- The score is given **only for the criterion shown**. The answer may be
  good or bad in some other respect; that does not count here.
- The expected answer is an **example**, not the only correct form. An
  answer that says the same thing in other words can get full marks.
- Mark a task you are not sure about as **"uncertain"**.
  Guessing spoils the agreement measurement.

## Why it matters

Your scores are not used to train a model. They are for **measuring the
automatic judge** the platform uses: the judge's scores are compared with
yours and the agreement between them is reported.

That is why **you do not see what the judge said**. If you did, your
score would drift toward it and the measurement would lose its meaning.
"""


async def build_reference_project(
    session: AsyncSession,
    *,
    eval_run: EvaluationRun,
    user_id: uuid.UUID,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    guideline_md: str | None = None,
    name: str | None = None,
) -> LabelProject:
    """Generates a human reference set from a completed evaluation.

    Only samples THE JUDGE SCORED are picked: in an unscored sample
    there is nothing to compare.
    """
    results = eval_run.results_json or {}
    judge_block = results.get("judge")
    if not isinstance(judge_block, dict):
        raise ConflictError(
            "This evaluation did not use a judge; no reference set can be generated.",
            code="judge_not_used",
        )

    suite = (
        await session.execute(
            select(EvaluationSuite).where(EvaluationSuite.id == eval_run.suite_id)
        )
    ).scalar_one()

    predictions = await evaluation_service.load_predictions(eval_run.id)
    scored = [p for p in predictions if isinstance(p.get("judge_score"), int | float)]
    if not scored:
        raise ConflictError(
            "The judge did not score any sample; there is nothing to compare.",
            code="no_judge_scores",
        )

    if sample_size < 1:
        raise ValidationError("The sample size must be at least 1.", code="invalid_sample_size")
    rng = random.Random(seed)
    # Seeded and ORDERED sampling: a set generated twice from the same evaluation
    # is the same, otherwise the two kappas could not be compared.
    indices = sorted(rng.sample(range(len(scored)), k=min(sample_size, len(scored))))
    rows = [scored[i] for i in indices]

    scale = judge_block.get("scale") or [1, 5]
    criteria = judge_block.get("criteria") or []
    criterion = str(criteria[0]) if criteria else "general"

    return await labeling.create_label_project(
        session,
        project_id=eval_run.project_id,
        name=name or f"Judge reference - {suite.name}",
        description=(
            f"{len(rows)} samples picked from evaluation {eval_run.id} "
            f"(seed {seed}). Human scores are used to measure the judge's validity."
        ),
        kind=LabelTaskKind.JUDGE_SCORE,
        source_dataset_version_id=suite.dataset_version_id,
        label_schema={
            # The scale is the SAME as the judge's; kappa can only be computed
            # over the same set of categories.
            "scale": list(scale),
            "criterion": criterion,
            "version": "1",
        },
        user_id=user_id,
        guideline_md=guideline_md or DEFAULT_GUIDELINE,
        rows=rows,
        source_eval_run_id=eval_run.id,
    )


async def compute(
    session: AsyncSession,
    label_project: LabelProject,
    *,
    weights: str = "linear",
) -> dict[str, Any]:
    """Matches human scores with judge scores and measures agreement.

    Matching is done on `prediction_id`. The judge's score is NOT in the
    task payload (see the module docstring); it is read here from the
    predictions file.
    """
    if label_project.kind != str(LabelTaskKind.JUDGE_SCORE):
        raise ValidationError(
            "This project is not a judge reference set.", code="not_a_judge_reference"
        )
    if label_project.source_eval_run_id is None:
        raise ConflictError(
            "The reference set's source evaluation was deleted; agreement cannot be computed.",
            code="source_evaluation_missing",
        )

    predictions = await evaluation_service.load_predictions(label_project.source_eval_run_id)
    judge_by_id = {
        str(p.get("id")): float(p["judge_score"])
        for p in predictions
        if isinstance(p.get("judge_score"), int | float) and p.get("id") is not None
    }

    pairs = (
        await session.execute(
            select(LabelTask, LabelAnnotation)
            .join(LabelAnnotation, LabelAnnotation.label_task_id == LabelTask.id)
            .where(LabelTask.label_project_id == label_project.id)
            .order_by(LabelTask.order_index)
        )
    ).all()

    judge_scores: list[int] = []
    human_scores: list[int] = []
    uncertain = 0
    unmatched = 0
    for task, annotation in pairs:
        if annotation.is_uncertain:
            # "Not sure" is NOT a score. Adding it to the average or the
            # agreement would count an unmeasured judgment as measured.
            uncertain += 1
            continue
        prediction_id = str((task.payload_json or {}).get("prediction_id"))
        judge_value = judge_by_id.get(prediction_id)
        human_value = (annotation.value_json or {}).get("score")
        if judge_value is None or not isinstance(human_value, int):
            unmatched += 1
            continue
        # The judge score is a criteria average and may be fractional; the human
        # gives an integer. It is rounded to bring it to the same set of
        # categories - otherwise no value matches and kappa
        # drops to zero artificially.
        judge_scores.append(round(judge_value))
        human_scores.append(int(human_value))

    scale = label_project.label_schema_json.get("scale") or [1, 5]
    categories = list(range(int(scale[0]), int(scale[1]) + 1))

    report = agreement.compare(judge_scores, human_scores, weights=weights, categories=categories)
    report.update(
        {
            "label_project_id": str(label_project.id),
            "eval_run_id": str(label_project.source_eval_run_id),
            "criterion": label_project.label_schema_json.get("criterion"),
            "scale": list(scale),
            "uncertain_count": uncertain,
            "unmatched_count": unmatched,
            "annotated_count": len(pairs),
        }
    )
    log.info(
        "judge_agreement.computed",
        label_project_id=str(label_project.id),
        kappa=report["kappa"],
        items=report["item_count"],
    )
    return report


async def attach_to_evaluation(
    session: AsyncSession, label_project: LabelProject
) -> dict[str, Any]:
    """Writes the agreement report to the evaluation and RENEWS the validity verdict.

    If the verdict were not renewed, the judge would keep carrying the
    "not measured" stamp - even though the measurement was made. State
    kept in two places is a recurring bug class in this repo.
    """
    report = await compute(session, label_project)
    eval_run = (
        await session.execute(
            select(EvaluationRun).where(EvaluationRun.id == label_project.source_eval_run_id)
        )
    ).scalar_one_or_none()
    if eval_run is None:
        raise ConflictError("Source evaluation not found.", code="source_evaluation_missing")

    results = dict(eval_run.results_json or {})
    judge_block = results.get("judge")
    if not isinstance(judge_block, dict):
        raise ConflictError("This evaluation has no judge block.", code="judge_not_used")
    merged = {**judge_block, "human_agreement": report}
    results["judge"] = evaluation_service.apply_judge_validity(merged)
    eval_run.results_json = results
    await session.flush()
    return report
