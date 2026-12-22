"""Model registry: ModelVersion state machine and promote gate (Section 12.4).

MLflow Model Registry is NOT used; this table is the single source of truth.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, NotFoundError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.enums import EvaluationStatus, ModelVersionStatus
from app.models.evaluation import EvaluationRun, EvaluationSuite
from app.models.model import FineTunedModel, ModelVersion
from app.models.training import TrainingRun
from app.schemas.model import PromoteGateResult
from app.services import paired

log = get_logger(__name__)

ALLOWED_STATUS_TRANSITIONS: dict[ModelVersionStatus, frozenset[ModelVersionStatus]] = {
    ModelVersionStatus.DRAFT: frozenset(
        {ModelVersionStatus.VALIDATED, ModelVersionStatus.ARCHIVED}
    ),
    ModelVersionStatus.VALIDATED: frozenset(
        {ModelVersionStatus.PROMOTED, ModelVersionStatus.DRAFT, ModelVersionStatus.ARCHIVED}
    ),
    ModelVersionStatus.PROMOTED: frozenset({ModelVersionStatus.ARCHIVED}),
    ModelVersionStatus.ARCHIVED: frozenset({ModelVersionStatus.DRAFT}),
}


def is_better(key: str, candidate: float, incumbent: float) -> bool:
    # The direction rule lives in one place: metric_semantics (the panel, checkpoint
    # selection and retention use the same rule).
    from app.services.metric_semantics import is_better as _is_better

    return _is_better(key, candidate, incumbent)


async def get_version(session: AsyncSession, version_id: uuid.UUID) -> ModelVersion:
    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Model version not found.")
    return version


async def project_id_for_version(session: AsyncSession, version: ModelVersion) -> uuid.UUID:
    model = (
        await session.execute(
            select(FineTunedModel).where(FineTunedModel.id == version.fine_tuned_model_id)
        )
    ).scalar_one()
    return model.project_id


async def next_version_no(session: AsyncSession, fine_tuned_model_id: uuid.UUID) -> int:
    """Takes the model's next version number.

    A deleted version's number is not given out again: "v2" in the audit log, a
    model card or a published repo name must keep meaning one version. The model
    row is locked, so two versions created at once cannot take the same number;
    the highest existing number also counts, for rows written directly.
    """
    model = (
        await session.execute(
            select(FineTunedModel).where(FineTunedModel.id == fine_tuned_model_id).with_for_update()
        )
    ).scalar_one_or_none()
    if model is None:
        raise NotFoundError("Model not found.")
    highest = (
        await session.execute(
            select(func.max(ModelVersion.version_no)).where(
                ModelVersion.fine_tuned_model_id == fine_tuned_model_id
            )
        )
    ).scalar_one() or 0
    model.last_version_no = max(int(model.last_version_no or 0), int(highest)) + 1
    return model.last_version_no


async def create_version(
    session: AsyncSession,
    *,
    fine_tuned_model_id: uuid.UUID,
    source_run_id: uuid.UUID,
    source_checkpoint_id: uuid.UUID | None,
    notes: str | None,
) -> ModelVersion:
    run = (
        await session.execute(select(TrainingRun).where(TrainingRun.id == source_run_id))
    ).scalar_one_or_none()
    if run is None:
        raise NotFoundError("Source run not found.")

    version_no = await next_version_no(session, fine_tuned_model_id)

    version = ModelVersion(
        fine_tuned_model_id=fine_tuned_model_id,
        version_no=version_no,
        source_run_id=source_run_id,
        source_checkpoint_id=source_checkpoint_id or run.best_checkpoint_id,
        status=str(ModelVersionStatus.DRAFT),
        metrics_snapshot_json=dict(run.final_metrics_json or {}),
        is_mock=run.is_mock,
        notes=notes,
    )
    session.add(version)
    await session.flush()
    return version


async def gold_suite(session: AsyncSession, project_id: uuid.UUID) -> EvaluationSuite | None:
    return (
        await session.execute(
            select(EvaluationSuite).where(
                EvaluationSuite.project_id == project_id,
                EvaluationSuite.is_gold.is_(True),
            )
        )
    ).scalar_one_or_none()


async def current_promoted(
    session: AsyncSession, fine_tuned_model_id: uuid.UUID
) -> ModelVersion | None:
    return (
        await session.execute(
            select(ModelVersion).where(
                ModelVersion.fine_tuned_model_id == fine_tuned_model_id,
                ModelVersion.status == str(ModelVersionStatus.PROMOTED),
            )
        )
    ).scalar_one_or_none()


def _latency_delta(candidate: dict[str, Any], incumbent: dict[str, Any]) -> dict[str, Any]:
    """Latency difference between two evaluations.

    If it was not measured, nothing is made up: `measured: False` is returned
    and the UI shows it as "not measured".
    """
    left = candidate.get("latency") or {}
    right = incumbent.get("latency") or {}
    if not (left.get("measured") and right.get("measured")):
        return {"measured": False}

    result: dict[str, Any] = {"measured": True}
    for key in ("p50_ms", "p95_ms", "mean_ms"):
        new_value, old_value = left.get(key), right.get(key)
        if not isinstance(new_value, int | float) or not isinstance(old_value, int | float):
            continue
        result[key] = {
            "candidate": new_value,
            "incumbent": old_value,
            "delta": round(new_value - old_value, 3),
            "relative": round((new_value - old_value) / old_value, 4) if old_value else None,
        }
    return result


def _significance(
    candidate: dict[str, Any],
    incumbent: dict[str, Any],
    metric: str,
    *,
    paired_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Is the difference between two results larger than the measurement uncertainty?

    The signals:

      - `paired`: the interval of the per-sample difference, candidate minus
        incumbent, over the SAME gold set samples (`paired.py`). Both versions
        answered the same questions, so this is the test that decides when it
        exists: the difference is noise exactly when the interval holds zero.
      - `intervals_overlap` and `below_detectable`: the older signals, which
        treat the two results as independent. They decide only when no paired
        result is possible (`paired_unavailable` says why); they are
        conservative and miss most real differences.

    `noise` is the ONE answer the gate and the promote dialog both read.

    The decision is NOT changed - the gate still works on the primary metric.
    What happens here is TELLING the user how reliable the difference is.
    """
    result: dict[str, Any] = {"metric": metric}
    candidate_confidence = candidate.get("confidence") or {}
    incumbent_confidence = incumbent.get("confidence") or {}

    sample_counts = [
        int(c["sample_count"])
        for c in (candidate_confidence, incumbent_confidence)
        if isinstance(c.get("sample_count"), int)
    ]
    if sample_counts:
        result["sample_count"] = min(sample_counts)
        result["underpowered"] = any(
            bool(c.get("underpowered")) for c in (candidate_confidence, incumbent_confidence)
        )

    # The threshold is read from WHICHEVER of the two sides has it. An old
    # evaluation (run before this feature was added) does not carry
    # `confidence`; rather than silently skipping significance because of
    # one-sided data, the side that has it is used.
    detectable = candidate_confidence.get(
        "minimum_detectable_difference"
    ) or incumbent_confidence.get("minimum_detectable_difference")
    candidate_value = metric_value(candidate, metric)
    incumbent_value = metric_value(incumbent, metric)
    if isinstance(detectable, int | float) and None not in (candidate_value, incumbent_value):
        difference = abs(float(candidate_value) - float(incumbent_value))  # type: ignore[arg-type]
        result["minimum_detectable_difference"] = detectable
        result["observed_difference"] = round(difference, 6)
        result["below_detectable"] = difference < float(detectable)

    left = (candidate_confidence.get("intervals") or {}).get(metric)
    right = (incumbent_confidence.get("intervals") or {}).get(metric)
    from app.services.comparison import intervals_overlap

    # Overlap is defined in ONE place; the comparison screen uses the same function.
    # Two separate definitions could give two different verdicts on the same two results.
    overlap = intervals_overlap(left, right)
    if overlap is not None:
        result["candidate_interval"] = left
        result["incumbent_interval"] = right
        result["intervals_overlap"] = overlap

    if paired_result is not None and paired_result.get("available"):
        result["paired"] = {
            key: paired_result[key]
            for key in ("method", "difference", "ci", "pairs", "level", "distinguishable")
        }
        result["noise"] = not paired_result["distinguishable"]
    else:
        if paired_result is not None:
            result["paired_unavailable"] = paired_result.get("reason")
        result["noise"] = bool(result.get("below_detectable") or result.get("intervals_overlap"))
    return result


def _reason(code: str, **params: Any) -> dict[str, Any]:
    """Coded sentence for the gate reason: the UI builds it from `promoteGate.<code>`."""
    return {"code": code, "params": params}


async def evaluate_promote_gate(session: AsyncSession, version: ModelVersion) -> PromoteGateResult:
    """Promotion gate: gold set result AND compliance file.

    The two gates are evaluated together. The gold set gate answers "is this
    version better than the previous one", the evidence gate answers "is it
    documented how this version was produced". If the latter is missing,
    promotion is BLOCKED; the user can pass by writing a justification, and the
    justification goes both to the audit log and to the promotion record of the
    compliance file.

    "Not measured" is not passed silently: previously, if no gold set was defined,
    the gate was not applied at all and promotion happened without any evidence.
    """
    from app.services import dossier as dossier_service

    result = await _evaluate_gold_gate(session, version)
    if version.is_mock:
        return result

    built = await dossier_service.build(session, version)
    dossier_gate = dossier_service.gate(built)
    result.dossier = dossier_gate
    if dossier_gate["complete"]:
        return result

    missing = ", ".join(dossier_gate["missing_items"])
    gap_reason = (
        f"The compliance dossier is incomplete ({missing}); a version with missing evidence "
        "cannot be promoted."
    )
    if result.allowed:
        return result.model_copy(
            update={
                "allowed": False,
                "reason": gap_reason,
                "reason_parts": [_reason("dossier_incomplete", missing_items=missing)],
                "requires_override": True,
            }
        )
    # If the gold gate already blocks, both reasons are written TOGETHER; hiding
    # one would push the person writing the override to decide with partial information.
    return result.model_copy(
        update={
            "reason": f"{result.reason} Also: {gap_reason}",
            "reason_parts": [
                *result.reason_parts,
                _reason("dossier_incomplete", missing_items=missing, variant="also"),
            ],
            "requires_override": result.requires_override,
        }
    )


async def _evaluate_gold_gate(session: AsyncSession, version: ModelVersion) -> PromoteGateResult:
    """Gold set gate (Section 12.4).

    A result worse than the current `promoted` version BLOCKS promote; the user
    can override by writing a justification (it goes to the audit log).
    """

    if version.is_mock:
        return PromoteGateResult(
            allowed=False,
            reason="Versions derived from a mock (DEMO) run cannot be promoted to the registry.",
            reason_parts=[_reason("mock_version")],
            requires_override=False,
        )

    project_id = await project_id_for_version(session, version)
    suite = await gold_suite(session, project_id)
    if suite is None:
        return PromoteGateResult(
            allowed=True,
            reason="The project has no gold set; the gate was not applied.",
            reason_parts=[_reason("no_gold_suite")],
        )

    candidate_run = (
        await session.execute(
            select(EvaluationRun)
            .where(
                EvaluationRun.suite_id == suite.id,
                EvaluationRun.model_version_id == version.id,
                EvaluationRun.status == str(EvaluationStatus.COMPLETED),
            )
            .order_by(EvaluationRun.finished_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if candidate_run is None:
        return PromoteGateResult(
            allowed=False,
            reason=(
                "This version has not been evaluated on the gold set. "
                "Run the gold set evaluation first."
            ),
            reason_parts=[_reason("not_evaluated_on_gold")],
            gold_suite_id=suite.id,
            requires_override=True,
        )

    incumbent = await current_promoted(session, version.fine_tuned_model_id)
    if incumbent is None:
        return PromoteGateResult(
            allowed=True,
            reason="There is no promoted version yet; this is the first promotion.",
            reason_parts=[_reason("first_promote")],
            gold_suite_id=suite.id,
            candidate_metrics=dict(candidate_run.results_json or {}),
        )

    incumbent_run = (
        await session.execute(
            select(EvaluationRun)
            .where(
                EvaluationRun.suite_id == suite.id,
                EvaluationRun.model_version_id == incumbent.id,
                EvaluationRun.status == str(EvaluationStatus.COMPLETED),
            )
            .order_by(EvaluationRun.finished_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if incumbent_run is None:
        return PromoteGateResult(
            allowed=True,
            reason="The current version has no gold set result; no comparison could be made.",
            reason_parts=[_reason("incumbent_not_evaluated")],
            gold_suite_id=suite.id,
            candidate_metrics=dict(candidate_run.results_json or {}),
        )

    from app.services.evaluation import precision_mismatch

    mismatch = precision_mismatch(suite, candidate_run, incumbent_run)
    if mismatch is not None:
        # An old result measured on a 4-bit base cannot be compared with a bf16
        # measurement (the QLoRA adapter scored 1.000 on the 4-bit base, 0.470 on bf16).
        return PromoteGateResult(
            allowed=False,
            reason=(
                "The candidate and the current version were measured at different precisions "
                f"({mismatch['candidate']} / {mismatch['other'] or 'not recorded'}); "
                "the comparison is invalid. Re-evaluate the current version on the gold "
                "set."
            ),
            reason_parts=[
                _reason(
                    "precision_mismatch",
                    candidate=mismatch["candidate"],
                    **(
                        {"incumbent": mismatch["other"]}
                        if mismatch["other"]
                        else {"variant": "unrecorded"}
                    ),
                )
            ],
            gold_suite_id=suite.id,
            candidate_metrics=dict(candidate_run.results_json or {}),
            incumbent_metrics=dict(incumbent_run.results_json or {}),
            requires_override=True,
        )

    primary_key = str(
        (suite.metric_config_json or {}).get("primary_metric")
        or guess_primary_metric(candidate_run.results_json or {})
    )
    candidate_metrics = dict(candidate_run.results_json or {})
    incumbent_metrics = dict(incumbent_run.results_json or {})
    candidate_value = metric_value(candidate_metrics, primary_key)
    incumbent_value = metric_value(incumbent_metrics, primary_key)

    comparison = {
        "primary_metric": primary_key,
        "candidate": candidate_value,
        "incumbent": incumbent_value,
        "incumbent_version_id": str(incumbent.id),
        "incumbent_version_no": incumbent.version_no,
        # Quality alone does not decide. Cost is carried too, so the promotion screen
        # can show "accuracy went up but so did latency".
        "latency": _latency_delta(candidate_metrics, incumbent_metrics),
        # Is the difference NOISE? The gate used to compare two numbers and decide,
        # without SAYING whether the gap between them was larger than the
        # measurement uncertainty. On a 51-sample gold set a 5% difference cannot be
        # told apart; the gate counted it as "better" and promoted.
        "significance": _significance(
            candidate_metrics,
            incumbent_metrics,
            primary_key,
            paired_result=paired.paired_difference(
                await paired.load_indexed_rows(incumbent_run.id),
                await paired.load_indexed_rows(candidate_run.id),
                primary_key,
            ),
        ),
    }

    if candidate_value is None or incumbent_value is None:
        return PromoteGateResult(
            allowed=True,
            reason=f"The '{primary_key}' metric could not be compared; the gate was not applied.",
            reason_parts=[_reason("metric_not_comparable", metric=primary_key)],
            gold_suite_id=suite.id,
            candidate_metrics=candidate_metrics,
            incumbent_metrics=incumbent_metrics,
            comparison=comparison,
        )

    better = is_better(primary_key, candidate_value, incumbent_value)
    comparison["is_better"] = better
    comparison["delta"] = round(candidate_value - incumbent_value, 6)
    # If the difference is smaller than the measurement uncertainty, this is SAID.
    # Promotion is still possible; what is blocked is silently calling it "better".
    significance = comparison["significance"]
    noise = isinstance(significance, dict) and bool(significance.get("noise"))
    caveat = (
        " However, the difference is smaller than the measurement uncertainty: on this "
        "gold set a difference this size cannot be told apart from noise."
        if noise
        else ""
    )
    values = {"metric": primary_key, "candidate": candidate_value, "incumbent": incumbent_value}
    if better:
        return PromoteGateResult(
            allowed=True,
            reason=(
                f"Better than the current version on the gold set '{primary_key}' metric "
                f"({candidate_value} / {incumbent_value})." + caveat
            ),
            reason_parts=[
                _reason("better", **values),
                *([_reason("noise_caveat")] if noise else []),
            ],
            gold_suite_id=suite.id,
            candidate_metrics=candidate_metrics,
            incumbent_metrics=incumbent_metrics,
            comparison=comparison,
        )
    # If the two values are EXACTLY equal, saying "worse" is wrong; there is no
    # difference. If the difference is below the measurement threshold, saying
    # "worse" presents something unmeasurable as measured. In both cases promote
    # is BLOCKED (no evidence, no promotion) but the reason is written correctly.
    difference = abs(candidate_value - incumbent_value)
    if difference == 0:
        blocked_reason = (
            f"NO difference on the gold set '{primary_key}' metric "
            f"({candidate_value}). Not promoted, because it was not shown to be better."
        )
        blocked_part = _reason("no_difference", metric=primary_key, candidate=candidate_value)
    elif noise:
        blocked_reason = (
            f"The difference on the gold set '{primary_key}' metric is BELOW the "
            f"measurement uncertainty ({candidate_value} / {incumbent_value}). On this gold "
            f"set ({significance.get('sample_count') if isinstance(significance, dict) else '?'} "
            "examples) a difference this size "
            "cannot be told apart from noise; not promoted."
        )
        sample_count = significance.get("sample_count") if isinstance(significance, dict) else None
        blocked_part = _reason(
            "below_detectable",
            metric=primary_key,
            candidate=candidate_value,
            incumbent=incumbent_value,
            sample_count=sample_count if sample_count is not None else "?",
        )
    else:
        blocked_reason = (
            f"WORSE than the current promoted version on the gold set '{primary_key}' "
            f"metric ({candidate_value} / {incumbent_value}). Promotion blocked."
        )
        blocked_part = _reason("worse", **values)
    return PromoteGateResult(
        allowed=False,
        reason=blocked_reason,
        reason_parts=[blocked_part],
        gold_suite_id=suite.id,
        candidate_metrics=candidate_metrics,
        incumbent_metrics=incumbent_metrics,
        comparison=comparison,
        requires_override=True,
    )


def guess_primary_metric(results: dict[str, Any]) -> str:
    from app.services.metric_semantics import primary_metric_key

    key = primary_metric_key(results)
    if key is not None:
        return key
    return next(iter(results), "eval_loss")


def metric_value(results: dict[str, Any], key: str) -> float | None:
    value = results.get(key)
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, dict) and isinstance(value.get("value"), int | float):
        return float(value["value"])
    return None


async def change_status(
    session: AsyncSession,
    version: ModelVersion,
    *,
    target: ModelVersionStatus,
    user_id: uuid.UUID,
    override_reason: str | None = None,
) -> tuple[ModelVersion, PromoteGateResult | None]:
    current = ModelVersionStatus(version.status)
    if target not in ALLOWED_STATUS_TRANSITIONS.get(current, frozenset()):
        raise ConflictError(
            f"Invalid status transition: {current} -> {target}",
            code="invalid_model_status_transition",
            detail={
                "allowed": sorted(
                    str(s) for s in ALLOWED_STATUS_TRANSITIONS.get(current, frozenset())
                )
            },
        )

    gate: PromoteGateResult | None = None
    if target == ModelVersionStatus.PROMOTED:
        gate = await evaluate_promote_gate(session, version)
        if not gate.allowed and (not gate.requires_override or not override_reason):
            await _emit_gate_blocked(session, version, gate="promote", reason=gate.reason)
        if not gate.allowed:
            if not gate.requires_override:
                raise ConflictError(gate.reason, code="promote_blocked")
            if not override_reason:
                raise ConflictError(
                    gate.reason + " You must write a justification to continue.",
                    code="promote_gate_override_required",
                    detail={"gate": gate.model_dump()},
                )
        # Only one promoted version per model.
        incumbent = await current_promoted(session, version.fine_tuned_model_id)
        if incumbent is not None and incumbent.id != version.id:
            incumbent.status = str(ModelVersionStatus.ARCHIVED)
            incumbent.archived_at = utcnow()

        version.promoted_at = utcnow()
        version.promoted_by_id = user_id

    if target == ModelVersionStatus.ARCHIVED:
        version.archived_at = utcnow()
    else:
        # A version coming back from the archive is live again. The archive time used
        # to stay: since the checkpoint deletion gate counted only versions with an empty
        # `archived_at` as "in use", the weights of a version returned to draft could be
        # deleted, and the dashboard dropped it from the count.
        version.archived_at = None

    version.status = str(target)
    await session.flush()
    return version, gate


async def delete_version(session: AsyncSession, version: ModelVersion) -> dict[str, int]:
    """PERMANENTLY deletes a model version record and its model card.

    The weights are not touched: they belong to the source checkpoint, which goes
    with its training. Deleting the version is what lets that training be deleted
    (`job_has_model_versions`). Not deleted, so nothing silently loses its source:

    - a promoted version (`version_promoted`): archive it first;
    - a version with exports (`version_has_exports`): their files and published
      copies name it; delete the exports first;
    - a version that was evaluated (`version_has_evaluations`): the results would
      go with the cascade; they go when their evaluation set is deleted;
    - a version trainings started from (`version_has_derived_trainings`): they
      would lose which weights they started from;
    - a version a RAG index embeds with (`version_used_by_rag`): the index could
      no longer embed queries;
    - a version with a pending approval request (`version_approval_pending`).

    Inference sessions and RAG measurements keep the source they recorded at
    creation; their link to the version is cleared by the database.
    """
    from app.models.enterprise import ApprovalRequest
    from app.models.outputs import ExportJob
    from app.models.rag import RagIndex
    from app.models.training import TrainingJob
    from app.services.approvals import PENDING

    if version.status == ModelVersionStatus.PROMOTED:
        raise ConflictError(
            "A promoted version cannot be deleted; archive it first.",
            code="version_promoted",
        )

    async def count(stmt: Any) -> int:
        return int((await session.execute(stmt)).scalar_one())

    exports = await count(
        select(func.count()).select_from(ExportJob).where(ExportJob.model_version_id == version.id)
    )
    if exports:
        raise ConflictError(
            "Exports were made from this version; delete them on the Exports page first.",
            code="version_has_exports",
            detail={"exports": exports},
        )
    evaluations = await count(
        select(func.count())
        .select_from(EvaluationRun)
        .where(EvaluationRun.model_version_id == version.id)
    )
    if evaluations:
        raise ConflictError(
            "This version was evaluated; its results go when their evaluation set is deleted.",
            code="version_has_evaluations",
            detail={"evaluations": evaluations},
        )
    trainings = await count(
        select(func.count())
        .select_from(TrainingJob)
        .where(TrainingJob.init_from_model_version_id == version.id)
    )
    if trainings:
        raise ConflictError(
            "Trainings started from this version's weights; they would lose where they "
            "started from.",
            code="version_has_derived_trainings",
            detail={"trainings": trainings},
        )
    indexes = await count(
        select(func.count()).select_from(RagIndex).where(RagIndex.model_version_id == version.id)
    )
    if indexes:
        raise ConflictError(
            "A RAG index embeds with this version; delete the corpus that holds it first.",
            code="version_used_by_rag",
            detail={"indexes": indexes},
        )
    approvals = await count(
        select(func.count())
        .select_from(ApprovalRequest)
        .where(
            ApprovalRequest.object_type == "model_version",
            ApprovalRequest.object_id == str(version.id),
            ApprovalRequest.status == PENDING,
        )
    )
    if approvals:
        raise ConflictError(
            "This version has a pending approval request; approve, reject or cancel it first.",
            code="version_approval_pending",
            detail={"approvals": approvals},
        )

    version_no = version.version_no
    await session.delete(version)
    await session.flush()
    log.info("registry.version_deleted", version_id=str(version.id), version_no=version_no)
    return {"version_no": version_no}


async def _emit_gate_blocked(
    session: AsyncSession, version: ModelVersion, *, gate: str, reason: str
) -> None:
    """Webhook when the gate blocks. BEFORE the error is raised and in a separate
    session: rolling back the request does not erase the notification."""
    from app.services import webhooks

    await webhooks.emit(
        "gate.blocked",
        project_id=await project_id_for_version(session, version),
        data={
            "gate": gate,
            "model_version_id": str(version.id),
            "version_no": version.version_no,
            "reason": reason,
        },
    )


async def set_gold_suite(
    session: AsyncSession, suite: EvaluationSuite, *, is_gold: bool
) -> EvaluationSuite:
    if is_gold:
        existing = await gold_suite(session, suite.project_id)
        if existing is not None and existing.id != suite.id:
            existing.is_gold = False
            # A partial unique index cannot be deferred: the old gold must be written
            # first, otherwise the same flush sees two golds.
            await session.flush()
    suite.is_gold = is_gold
    await session.flush()
    return suite
