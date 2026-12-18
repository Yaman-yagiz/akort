"""Behaviour of the evaluation history endpoints: suite trend and per-example diff.

Rows are written to the real tables (suite, evaluation run) and predictions are
put in the object store as `evaluations/<id>/predictions.jsonl`; the endpoints
build from these records. The trend shows the last N evaluations from oldest to
newest; the diff counts where two runs diverge on the same examples.
"""

from __future__ import annotations

import json
import uuid
from datetime import timedelta
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_registry import _make_real_run

pytestmark = [pytest.mark.integration, requires_docker]


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"deger-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _suite(project_id: str, *, primary: str | None = "f1_macro") -> str:
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion
    from app.models.evaluation import EvaluationSuite

    async with session_scope() as session:
        dataset = Dataset(
            project_id=uuid.UUID(project_id),
            name=f"gold-ds-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="text-classification",
            dataset_format="text-classification",
            classification="internal",
        )
        session.add(dataset)
        await session.flush()
        version = DatasetVersion(dataset_id=dataset.id, version_no=1, status="ready", row_count=6)
        session.add(version)
        await session.flush()
        suite = EvaluationSuite(
            project_id=uuid.UUID(project_id),
            name=f"suite-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="text-classification",
            dataset_version_id=version.id,
            metric_config_json={"primary_metric": primary} if primary else {},
        )
        session.add(suite)
        await session.flush()
        return str(suite.id)


async def _eval_run(
    project_id: str,
    suite_id: str,
    results: dict[str, Any],
    *,
    minutes_ago: int = 0,
    version_id: str | None = None,
    status: str = "completed",
    mock: bool = False,
    predictions: list[dict[str, Any]] | None = None,
) -> str:
    from app.core.config import settings
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.evaluation import EvaluationRun
    from app.services import storage
    from app.services.evaluation import predictions_key

    async with session_scope() as session:
        run = EvaluationRun(
            suite_id=uuid.UUID(suite_id),
            project_id=uuid.UUID(project_id),
            model_version_id=uuid.UUID(version_id) if version_id else None,
            status=status,
            results_json=results,
            is_mock=mock,
            finished_at=utcnow() - timedelta(minutes=minutes_ago)
            if status == "completed"
            else None,
        )
        session.add(run)
        await session.flush()
        run_id = run.id
    if predictions is not None:
        content = "\n".join(json.dumps(row, ensure_ascii=False) for row in predictions) + "\n"
        await storage.put_bytes(
            settings.s3_bucket_artifacts, predictions_key(run_id), content.encode()
        )
    return str(run_id)


# --- GET /evaluation-suites/{id}/trend ---------------------------------------------


async def test_the_trend_runs_oldest_to_newest_with_deltas_and_version_labels(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    suite_id = await _suite(project_id)
    versions = [
        await _make_real_run(seeded["project_id"], {"eval/f1_macro": value})
        for value in (0.6, 0.7, 0.65)
    ]
    first = await _eval_run(
        project_id,
        suite_id,
        {"f1_macro": 0.6},
        minutes_ago=30,
        version_id=versions[0]["version_id"],
    )
    second = await _eval_run(
        project_id,
        suite_id,
        {"f1_macro": 0.7},
        minutes_ago=20,
        version_id=versions[1]["version_id"],
    )
    third = await _eval_run(
        project_id,
        suite_id,
        {
            "f1_macro": 0.65,
            "confidence": {
                "intervals": {"f1_macro": [0.55, 0.75]},
                "sample_count": 120,
                "minimum_detectable_difference": 0.08,
            },
        },
        minutes_ago=10,
        version_id=versions[2]["version_id"],
    )
    # Left out of the curve: mock evaluation, unfinished run.
    await _eval_run(project_id, suite_id, {"f1_macro": 0.99}, minutes_ago=5, mock=True)
    await _eval_run(project_id, suite_id, {"f1_macro": 0.1}, status="running")

    response = await client.get(
        f"/api/v1/evaluation-suites/{suite_id}/trend", headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    trend = response.json()
    assert trend["suite_id"] == suite_id
    assert trend["metric"] == "f1_macro"
    assert trend["lower_is_better"] is False
    assert [point["eval_run_id"] for point in trend["points"]] == [first, second, third]
    assert [point["value"] for point in trend["points"]] == [0.6, 0.7, 0.65]
    assert [point["delta"] for point in trend["points"]] == [None, 0.1, -0.05]
    assert [point["improved"] for point in trend["points"]] == [None, True, False]
    # The last change is below the measurement uncertainty: the drop in the line is not real.
    assert [point["noise"] for point in trend["points"]] == [None, None, True]
    assert trend["points"][2]["interval"] == [0.55, 0.75]
    assert trend["points"][2]["sample_count"] == 120
    assert [point["version_no"] for point in trend["points"]] == [1, 1, 1]
    assert trend["points"][0]["model_version_id"] == versions[0]["version_id"]
    assert trend["points"][0]["model_name"].startswith("registry-model-")
    assert (trend["best"], trend["latest"]) == (0.7, 0.65)
    assert trend["excluded_mock"] == 1


async def test_a_limited_trend_keeps_the_newest_evaluations(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """`limit` gives the last N evaluations.

    The query used to sort oldest to newest and then cut: on a suite with more
    evaluations than the limit the trend showed the OLDEST N points, and the "last
    value" was not the actual last evaluation.
    """
    project_id = str(seeded["project_id"])
    suite_id = await _suite(project_id)
    ids = [
        await _eval_run(project_id, suite_id, {"f1_macro": value}, minutes_ago=minutes)
        for value, minutes in ((0.5, 40), (0.6, 30), (0.7, 20), (0.8, 10))
    ]

    response = await client.get(
        f"/api/v1/evaluation-suites/{suite_id}/trend",
        params={"limit": 2},
        headers=researcher_headers,
    )
    assert response.status_code == 200, response.text
    trend = response.json()
    assert [point["eval_run_id"] for point in trend["points"]] == ids[2:]
    assert [point["value"] for point in trend["points"]] == [0.7, 0.8]
    assert trend["latest"] == 0.8


async def test_the_trend_follows_a_requested_metric_and_stays_in_its_project(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    project_id = str(seeded["project_id"])
    suite_id = await _suite(project_id)
    await _eval_run(project_id, suite_id, {"f1_macro": 0.6, "eval_loss": 0.9}, minutes_ago=20)
    await _eval_run(project_id, suite_id, {"f1_macro": 0.7, "eval_loss": 0.7}, minutes_ago=10)
    # An evaluation without the requested metric does not become a point.
    await _eval_run(project_id, suite_id, {"f1_macro": 0.8}, minutes_ago=5)

    loss = (
        await client.get(
            f"/api/v1/evaluation-suites/{suite_id}/trend",
            params={"metric": "eval_loss"},
            headers=researcher_headers,
        )
    ).json()
    assert loss["metric"] == "eval_loss"
    assert loss["lower_is_better"] is True
    assert [point["value"] for point in loss["points"]] == [0.9, 0.7]
    # For loss, a drop is an improvement.
    assert loss["points"][1]["improved"] is True
    assert loss["best"] == 0.7

    foreign_project = await _project(client, admin_headers)
    foreign_suite = await _suite(foreign_project)
    denied = await client.get(
        f"/api/v1/evaluation-suites/{foreign_suite}/trend", headers=researcher_headers
    )
    assert denied.status_code == 403
    missing = await client.get(
        f"/api/v1/evaluation-suites/{uuid.uuid4()}/trend", headers=researcher_headers
    )
    assert missing.status_code == 404


# --- GET /evaluation-runs/{id}/diff ------------------------------------------------


def _prediction(example_id: str, truth: str, predicted: str) -> dict[str, Any]:
    return {"id": example_id, "text": f"ornek {example_id}", "y_true": truth, "y_pred": predicted}


BASE_PREDICTIONS = [
    _prediction("a", "saldiri", "saldiri"),
    _prediction("b", "saldiri", "zararsiz"),
    _prediction("c", "zararsiz", "zararsiz"),
    _prediction("d", "zararsiz", "saldiri"),
    _prediction("e", "saldiri", "saldiri"),
    _prediction("yalniz-taban", "saldiri", "saldiri"),
]
# a: both correct, b: fixed, c: broke, d: both wrong, e: broke.
CANDIDATE_PREDICTIONS = [
    _prediction("e", "saldiri", "zararsiz"),
    _prediction("d", "zararsiz", "saldiri"),
    _prediction("c", "zararsiz", "saldiri"),
    _prediction("b", "saldiri", "saldiri"),
    _prediction("a", "saldiri", "saldiri"),
]


async def test_the_diff_matches_examples_by_id_and_names_what_regressed(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    suite_id = await _suite(project_id)
    base = await _eval_run(
        project_id, suite_id, {"f1_macro": 0.6}, minutes_ago=20, predictions=BASE_PREDICTIONS
    )
    candidate = await _eval_run(
        project_id, suite_id, {"f1_macro": 0.6}, minutes_ago=10, predictions=CANDIDATE_PREDICTIONS
    )

    response = await client.get(
        f"/api/v1/evaluation-runs/{candidate}/diff",
        params={"against": base},
        headers=researcher_headers,
    )
    assert response.status_code == 200, response.text
    diff = response.json()
    assert (diff["base_run_id"], diff["candidate_run_id"]) == (base, candidate)
    assert diff["suite_id"] == suite_id
    assert diff["task_type"] == "text-classification"
    # The order differs but the ids match.
    assert diff["matched_by"] == "id"
    assert diff["counts"] == {
        "base_total": 6,
        "candidate_total": 5,
        "compared": 5,
        "unmatched": 1,
        "regressed": 2,
        "improved": 1,
        "unchanged": 0,
        "both_correct": 1,
        "both_wrong": 1,
    }
    # Even if the mean stays the same the model changed: three examples swapped places.
    assert diff["churn"] == 3
    assert {row["id"] for row in diff["regressed"]} == {"c", "e"}
    regressed_c = next(row for row in diff["regressed"] if row["id"] == "c")
    assert regressed_c == {
        "id": "c",
        "text": "ornek c",
        "y_true": "zararsiz",
        "base_pred": "zararsiz",
        "candidate_pred": "saldiri",
        "base_score": 1.0,
        "candidate_score": 0.0,
        "delta": -1.0,
    }
    assert [row["id"] for row in diff["improved"]] == ["b"]

    top = (
        await client.get(
            f"/api/v1/evaluation-runs/{candidate}/diff",
            params={"against": base, "top_n": 1},
            headers=researcher_headers,
        )
    ).json()
    assert len(top["regressed"]) == 1
    assert top["counts"]["regressed"] == 2


async def test_the_diff_refuses_pairs_that_cannot_be_compared(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    project_id = str(seeded["project_id"])
    suite_id = await _suite(project_id)
    other_suite = await _suite(project_id)
    done = await _eval_run(project_id, suite_id, {"f1_macro": 0.6}, predictions=BASE_PREDICTIONS)
    running = await _eval_run(project_id, suite_id, {}, status="running")
    elsewhere = await _eval_run(
        project_id, other_suite, {"f1_macro": 0.6}, predictions=BASE_PREDICTIONS
    )

    async def diff(candidate: str, against: str) -> Any:
        return await client.get(
            f"/api/v1/evaluation-runs/{candidate}/diff",
            params={"against": against},
            headers=researcher_headers,
        )

    same = await diff(done, done)
    assert (same.status_code, same.json()["code"]) == (422, "same_evaluation")
    mismatch = await diff(done, elsewhere)
    assert (mismatch.status_code, mismatch.json()["code"]) == (422, "suite_mismatch")
    unfinished = await diff(done, running)
    assert (unfinished.status_code, unfinished.json()["code"]) == (422, "evaluation_not_completed")
    missing = await diff(done, str(uuid.uuid4()))
    assert missing.status_code == 404

    foreign_project = await _project(client, admin_headers)
    foreign_suite = await _suite(foreign_project)
    foreign = await _eval_run(
        foreign_project, foreign_suite, {"f1_macro": 0.6}, predictions=BASE_PREDICTIONS
    )
    denied = await diff(foreign, done)
    assert denied.status_code == 403
    assert "ornek" not in denied.text
