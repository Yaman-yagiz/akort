"""The saved model's metrics do not add a point to the time series.

When `load_best_model_at_end` restores the best checkpoint, the end-of-training
evaluation measures the saved model, NOT THE LAST STEP. Previously this measurement
was written as a second point at the last step; since the chart shows the latest
value at a step, the real value of that step was lost (in live data, at
step 6 PR-AUC was 0.79 while the chart showed 0.75 - the best checkpoint's value -;
897 series had two points at the same step).
"""

from __future__ import annotations

import sys
import uuid
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from app.db.base import utcnow

from .conftest import requires_docker

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from common import early_stop  # noqa: E402
from common.callbacks import PlatformCallback  # noqa: E402


class _Reporter:
    """The surface PlatformCallback uses; records the calls."""

    def __init__(self) -> None:
        self.metrics: list[tuple[str, float, int]] = []
        self.finals: list[dict[str, Any]] = []

    def metric(self, key: str, value: float, *, step: int, epoch: float | None = None) -> None:
        self.metrics.append((key, value, step))

    def final_metrics(
        self, metrics: dict[str, float], *, step: int, best_step: int | None = None
    ) -> None:
        self.finals.append({"metrics": metrics, "step": step, "best_step": best_step})

    def progress(self, **_: Any) -> None: ...

    def heartbeat(self) -> None: ...

    def stage(self, _name: str) -> None: ...

    def warning(self, *_: Any, **__: Any) -> None: ...

    def should_stop(self) -> bool:
        return False


class _Trainer:
    """Like `Trainer.evaluate()`: calls on_evaluate first, then on_log."""

    def __init__(self, *, step: int, best: int | None, logged_at_last_step: bool) -> None:
        self.reporter = _Reporter()
        self.callback = PlatformCallback(self.reporter, artifact_prefix="runs/x")
        self.callback_handler = SimpleNamespace(callbacks=[object(), self.callback])
        self.args = SimpleNamespace(load_best_model_at_end=best is not None)
        history = [{"step": 3, "eval_loss": 1.2561, "eval_pr_auc": 0.7531}]
        if logged_at_last_step:
            history.append({"step": step, "eval_loss": 1.203, "eval_pr_auc": 0.7896})
        self.state = SimpleNamespace(
            global_step=step,
            epoch=2.0,
            log_history=history,
            best_model_checkpoint=f"/workspace/output/checkpoint-{best}" if best else None,
        )
        self.evaluations = 0

    def evaluate(self) -> dict[str, float]:
        self.evaluations += 1
        metrics = {"eval_loss": 1.2561, "eval_pr_auc": 0.7531, "epoch": 2.0}
        self.callback.on_evaluate(self.args, self.state, SimpleNamespace(), metrics=metrics)
        self.callback.on_log(self.args, self.state, SimpleNamespace(), logs=metrics)
        return metrics


def test_the_saved_models_evaluation_goes_to_the_summary_not_the_series() -> None:
    trainer = _Trainer(step=6, best=3, logged_at_last_step=True)
    trainer.callback._last_eval = (6, 1.203)

    result = early_stop.final_evaluation(trainer)

    assert trainer.evaluations == 1, "the saved model must be measured"
    assert result["eval_loss"] == 1.2561
    assert trainer.reporter.finals == [
        {"metrics": {"eval/loss": 1.2561, "eval/pr_auc": 0.7531}, "step": 6, "best_step": 3}
    ]
    assert not [m for m in trainer.reporter.metrics if m[0].startswith("eval/")], (
        "a second eval point was written for the last step"
    )
    # The step value written to the checkpoint is not overwritten by the saved model's
    # measurement.
    assert trainer.callback._last_eval == (6, 1.203)
    assert trainer.callback._final is None


def test_the_same_model_is_not_measured_twice() -> None:
    trainer = _Trainer(step=6, best=6, logged_at_last_step=True)
    result = early_stop.final_evaluation(trainer)
    assert trainer.evaluations == 0
    assert result["eval_loss"] == 1.203
    assert trainer.reporter.finals == []


def test_an_unmeasured_last_step_is_an_ordinary_point() -> None:
    """If the model did not change, the last step's measurement is that step's real value."""
    trainer = _Trainer(step=6, best=None, logged_at_last_step=False)
    early_stop.final_evaluation(trainer)
    assert trainer.reporter.finals == []
    assert ("eval/loss", 1.2561, 6) in trainer.reporter.metrics


@pytest.mark.parametrize(
    ("checkpoint", "expected"),
    [("/w/checkpoint-40", 40), ("/w/checkpoint-40/", 40), ("", None), ("/w/final", None)],
)
def test_best_step_is_read_from_the_checkpoint_name(checkpoint: str, expected: int | None) -> None:
    trainer = SimpleNamespace(state=SimpleNamespace(best_model_checkpoint=checkpoint))
    assert early_stop.best_step(trainer) == expected


# --- Backend -----------------------------------------------------------------


async def _run(project_id: uuid.UUID) -> tuple[Any, Any]:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"final-{uuid.uuid4().hex[:6]}",
            template_key="text-classification",
            template_version="1",
            config_json={"seed": 42},
            status="running",
            stage="training",
            provider_kind="mock",
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        return job.id, run.id


@requires_docker
@pytest.mark.integration
async def test_final_metrics_update_the_summary_without_adding_points(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.training import JobEvent, TrainingJob, TrainingMetric, TrainingRun
    from app.services.events import ingest_event
    from sqlalchemy import func, select

    job_id, run_id = await _run(seeded["project_id"])
    async with session_scope() as session:
        run = await session.get(TrainingRun, run_id)
        job = await session.get(TrainingJob, job_id)
        for event in (
            {"type": "metric", "key": "eval/loss", "value": 1.2561, "step": 3},
            {"type": "metric", "key": "eval/loss", "value": 1.203, "step": 6},
            {
                "type": "final_metrics",
                "step": 6,
                "best_step": 3,
                "metrics": {"eval/loss": 1.2561, "eval/pr_auc": 0.7531, "bad": "x"},
            },
        ):
            assert (await ingest_event(session, run=run, job=job, event=event))["accepted"]
    async with session_scope() as session:
        run = await session.get(TrainingRun, run_id)
        assert run.final_metrics_json == {"eval/loss": 1.2561, "eval/pr_auc": 0.7531}
        points = (
            await session.execute(
                select(func.count(TrainingMetric.id)).where(TrainingMetric.run_id == run_id)
            )
        ).scalar_one()
        assert points == 2
        timeline = (
            await session.execute(
                select(JobEvent.payload_json).where(
                    JobEvent.run_id == run_id, JobEvent.type == "final_metrics"
                )
            )
        ).scalar_one()
        assert timeline["best_step"] == 3

    series = (await client.get(f"/api/v1/runs/{run_id}/metrics", headers=researcher_headers)).json()
    assert [(p["step"], p["value"]) for p in series[0]["points"]] == [(3, 1.2561), (6, 1.203)]


@requires_docker
@pytest.mark.integration
async def test_legacy_second_points_at_the_same_step_are_not_charted(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The second point written by old runners: the first measurement per step in the series."""
    from app.db.session import session_scope
    from app.models.training import TrainingMetric

    _job_id, run_id = await _run(seeded["project_id"])
    now = utcnow()
    rows = [(3, 0.7531, 0), (6, 0.7896, 1), (6, 0.7531, 2)]
    async with session_scope() as session:
        session.add_all(
            TrainingMetric(
                run_id=run_id,
                step=step,
                epoch=None,
                key="eval/pr_auc",
                value=value,
                ts=now + timedelta(seconds=offset),
            )
            for step, value, offset in rows
        )
    body = (await client.get(f"/api/v1/runs/{run_id}/metrics", headers=researcher_headers)).json()
    assert [(p["step"], p["value"]) for p in body[0]["points"]] == [(3, 0.7531), (6, 0.7896)]
    assert body[0]["total_points"] == 2
    assert body[0]["downsampled"] is False


class _PerplexityReporter:
    def __init__(self) -> None:
        self.metrics: list[tuple[str, float, int]] = []
        self.finals: list[dict[str, Any]] = []

    def metric(self, key: str, value: float, *, step: int) -> None:
        self.metrics.append((key, value, step))

    def final_metrics(self, values: dict[str, float], *, step: int, best_step: int | None) -> None:
        self.finals.append({"values": values, "step": step, "best_step": best_step})


def test_perplexity_is_derived_from_the_final_loss() -> None:
    """SFT also reports `eval/perplexity`; this metric can be selected in a sweep."""
    import math

    reporter = _PerplexityReporter()
    trainer = SimpleNamespace(
        state=SimpleNamespace(global_step=12, best_model_checkpoint=None, log_history=[]),
        args=SimpleNamespace(load_best_model_at_end=False),
    )
    early_stop.report_perplexity(reporter, trainer, {"eval_loss": 1.5})
    assert reporter.metrics == [("eval/perplexity", pytest.approx(math.exp(1.5)), 12)]

    silent = _PerplexityReporter()
    early_stop.report_perplexity(silent, trainer, {"eval_accuracy": 0.9})
    assert silent.metrics == [] and silent.finals == []
