"""Yargic ile insan referansi arasindaki uyum, uctan uca.

Yargicin gecerliligi bugune kadar yalnizca kendi ic tutarliligina
dayaniyordu. Bir yargic tutarli, tarafsiz ve okunabilir olup yine de
YANLIS olabilir - tutarli bicimde yanlis. Bunu ancak disaridan bir
olcut soyler.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

# Yargicin puanlari ile insanin puanlari. Ilk on ornekte uyusuyorlar,
# sonraki onda yargic sistematik olarak yuksek veriyor.
JUDGE_SCORES = [5, 4, 3, 2, 1, 5, 4, 3, 2, 1] + [5] * 10
HUMAN_SCORES = [*[5, 4, 3, 2, 1, 5, 4, 3, 2, 1], 2, 1, 2, 1, 2, 1, 2, 1, 2, 1]


async def _evaluation_with_judge(project_id: Any) -> tuple[uuid.UUID, uuid.UUID]:
    """Yargic kullanmis, tamamlanmis bir degerlendirme uretir."""
    from app.core.config import settings
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion
    from app.models.enums import EvaluationStatus
    from app.models.evaluation import EvaluationRun, EvaluationSuite
    from app.services import evaluation as service
    from app.services import storage

    async with session_scope() as session:
        dataset = Dataset(
            project_id=project_id,
            name=f"yargic-ds-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="llm-sft",
            dataset_format="instruction",
            classification="internal",
        )
        session.add(dataset)
        await session.flush()
        version = DatasetVersion(
            dataset_id=dataset.id, version_no=1, status="ready", row_count=len(JUDGE_SCORES)
        )
        session.add(version)
        await session.flush()
        suite = EvaluationSuite(
            project_id=project_id,
            name=f"yargic-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="llm-sft",
            dataset_version_id=version.id,
            metric_config_json={},
        )
        session.add(suite)
        await session.flush()
        run = EvaluationRun(
            suite_id=suite.id,
            project_id=project_id,
            status=str(EvaluationStatus.COMPLETED),
            results_json={
                "judge": {
                    "mean": 3.5,
                    "scored_count": len(JUDGE_SCORES),
                    "scale": [1, 5],
                    "criteria": ["dogruluk"],
                    "distinct_scores": 5,
                    "parse_failure_rate": 0.0,
                    "degenerate": False,
                    "degenerate_criteria": [],
                }
            },
            finished_at=utcnow(),
        )
        session.add(run)
        await session.flush()
        run_id = run.id
        project = project_id

    rows = [
        {
            "id": index,
            "text": f"Soru {index}",
            "y_true": f"altin cevap {index}",
            "y_pred": f"model cevabi {index}",
            "judge_score": float(score),
        }
        for index, score in enumerate(JUDGE_SCORES)
    ]
    payload = ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode()
    await storage.put_bytes(
        settings.s3_bucket_artifacts,
        service.predictions_key(run_id),
        payload,
        content_type="application/x-ndjson",
    )
    return run_id, project


async def test_the_annotator_never_sees_the_judges_score(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Iki tarafin BAGIMSIZ olmasi sart.

    Insan yargicin puanini gorseydi verdigi puan ona demirlenir ve
    kappa uyumu degil, ETKIYI olcerdi.
    """
    run_id, _project_id = await _evaluation_with_judge(seeded["project_id"])
    created = await client.post(
        "/api/v1/labeling/judge-reference",
        json={"eval_run_id": str(run_id), "sample_size": 20, "seed": 1},
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    label_project_id = created.json()["id"]
    assert created.json()["kind"] == "judge-score"
    assert created.json()["source_eval_run_id"] == str(run_id)
    # Yonerge bos birakilmaz: yazili olmayan bir yonerge, her
    # etiketleyicinin kafasindaki farkli bir yonergedir.
    assert "puanlamak" in created.json()["guideline_md"]

    tasks = (
        await client.get(
            f"/api/v1/labeling/projects/{label_project_id}/tasks",
            params={"limit": 50},
            headers=researcher_headers,
        )
    ).json()
    assert tasks, "gorev uretilmedi"
    for task in tasks:
        payload = task["payload_json"]
        assert "judge_score" not in payload
        assert "judge_scores" not in payload
        # Ama eslestirme icin gereken kimlik VAR.
        assert payload["prediction_id"] is not None
        assert payload["answer"] and payload["reference"]


async def test_the_sample_is_seeded_so_two_reference_sets_are_comparable(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Ayni seed ayni ornekleri secmeli.

    Aksi halde ayni degerlendirmeden uretilen iki kappa farkli
    orneklere dayanir ve karsilastirilamaz.
    """
    run_id, _ = await _evaluation_with_judge(seeded["project_id"])

    async def indices(seed: int) -> list[Any]:
        created = await client.post(
            "/api/v1/labeling/judge-reference",
            json={"eval_run_id": str(run_id), "sample_size": 10, "seed": seed},
            headers=researcher_headers,
        )
        tasks = (
            await client.get(
                f"/api/v1/labeling/projects/{created.json()['id']}/tasks",
                params={"limit": 50},
                headers=researcher_headers,
            )
        ).json()
        return [task["payload_json"]["prediction_id"] for task in tasks]

    assert await indices(1) == await indices(1)
    assert await indices(1) != await indices(99)


async def test_the_agreement_flows_back_into_the_judge_verdict(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Olcum yapildiktan sonra yargic hala "olculmedi" damgasi tasimamali.

    Iki yerde tutulan bir durum, bu depoda tekrar eden hata sinifidir.
    """
    run_id, _ = await _evaluation_with_judge(seeded["project_id"])

    # Once: insan uyumu olculmemis.
    before = (
        await client.get(f"/api/v1/evaluation-runs/{run_id}", headers=researcher_headers)
    ).json()
    assert "human_agreement" not in (before["results_json"].get("judge") or {})

    created = await client.post(
        "/api/v1/labeling/judge-reference",
        json={"eval_run_id": str(run_id), "sample_size": 20, "seed": 1},
        headers=researcher_headers,
    )
    label_project_id = created.json()["id"]
    tasks = (
        await client.get(
            f"/api/v1/labeling/projects/{label_project_id}/tasks",
            params={"limit": 50},
            headers=researcher_headers,
        )
    ).json()

    for task in tasks:
        prediction_id = int(task["payload_json"]["prediction_id"])
        response = await client.post(
            f"/api/v1/labeling/tasks/{task['id']}/annotate",
            json={"value": {"score": HUMAN_SCORES[prediction_id]}},
            headers=researcher_headers,
        )
        assert response.status_code == 200, response.text

    report = (
        await client.post(
            f"/api/v1/labeling/projects/{label_project_id}/judge-agreement",
            headers=researcher_headers,
        )
    ).json()
    assert report["item_count"] == len(tasks)
    assert report["kappa"] is not None
    # Ham eslesme kappa'dan YUKSEK gorunur; fark raporlanir.
    assert report["raw_agreement"] > report["kappa"]
    assert report["inflation"] > 0

    after = (
        await client.get(f"/api/v1/evaluation-runs/{run_id}", headers=researcher_headers)
    ).json()
    judge_block = after["results_json"]["judge"]
    assert judge_block["human_agreement"]["kappa"] == report["kappa"]
    check = next(c for c in judge_block["validity"]["checks"] if c["name"] == "human_agreement")
    assert check["status"] != "not_measured", "olcum yapildi ama hukum guncellenmedi"


async def test_an_uncertain_annotation_is_not_counted_as_a_score(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """ "Emin degilim" bir puan DEGILDIR.

    Uyuma katmak, olculmemis bir yargiyi olculmus saymak olurdu.
    """
    run_id, _ = await _evaluation_with_judge(seeded["project_id"])
    created = await client.post(
        "/api/v1/labeling/judge-reference",
        json={"eval_run_id": str(run_id), "sample_size": 20, "seed": 1},
        headers=researcher_headers,
    )
    label_project_id = created.json()["id"]
    tasks = (
        await client.get(
            f"/api/v1/labeling/projects/{label_project_id}/tasks",
            params={"limit": 50},
            headers=researcher_headers,
        )
    ).json()

    for position, task in enumerate(tasks):
        prediction_id = int(task["payload_json"]["prediction_id"])
        await client.post(
            f"/api/v1/labeling/tasks/{task['id']}/annotate",
            json={
                "value": {"score": HUMAN_SCORES[prediction_id]},
                "is_uncertain": position < 5,
            },
            headers=researcher_headers,
        )

    report = (
        await client.post(
            f"/api/v1/labeling/projects/{label_project_id}/judge-agreement",
            headers=researcher_headers,
        )
    ).json()
    assert report["uncertain_count"] == 5
    assert report["item_count"] == len(tasks) - 5


async def test_a_score_outside_the_scale_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Olcek yargicinkiyle AYNI olmali; disina cikan puan kappa'yi
    hesaplanamaz kilardi."""
    run_id, _ = await _evaluation_with_judge(seeded["project_id"])
    created = await client.post(
        "/api/v1/labeling/judge-reference",
        json={"eval_run_id": str(run_id), "sample_size": 5, "seed": 1},
        headers=researcher_headers,
    )
    tasks = (
        await client.get(
            f"/api/v1/labeling/projects/{created.json()['id']}/tasks",
            params={"limit": 5},
            headers=researcher_headers,
        )
    ).json()
    response = await client.post(
        f"/api/v1/labeling/tasks/{tasks[0]['id']}/annotate",
        json={"value": {"score": 9}},
        headers=researcher_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "score_out_of_range"


async def test_an_evaluation_without_a_judge_cannot_produce_a_reference_set(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Karsilastirilacak bir sey yoksa kume uretmek anlamsizdir."""
    import uuid as _uuid

    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion
    from app.models.enums import EvaluationStatus
    from app.models.evaluation import EvaluationRun, EvaluationSuite

    project_id = seeded["project_id"]
    async with session_scope() as session:
        dataset = Dataset(
            project_id=project_id,
            name=f"yargicsiz-{_uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="text-classification",
            dataset_format="text-classification",
            classification="internal",
        )
        session.add(dataset)
        await session.flush()
        version = DatasetVersion(dataset_id=dataset.id, version_no=1, status="ready", row_count=5)
        session.add(version)
        await session.flush()
        suite = EvaluationSuite(
            project_id=project_id,
            name=f"yargicsiz-{_uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="text-classification",
            dataset_version_id=version.id,
            metric_config_json={},
        )
        session.add(suite)
        await session.flush()
        run = EvaluationRun(
            suite_id=suite.id,
            project_id=project_id,
            status=str(EvaluationStatus.COMPLETED),
            results_json={"accuracy": 0.8},
            finished_at=utcnow(),
        )
        session.add(run)
        await session.flush()
        run_id = run.id

    response = await client.post(
        "/api/v1/labeling/judge-reference",
        json={"eval_run_id": str(run_id)},
        headers=researcher_headers,
    )
    assert response.status_code == 409
    assert response.json()["code"] == "judge_not_used"
