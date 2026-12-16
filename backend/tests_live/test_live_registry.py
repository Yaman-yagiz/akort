"""Canli registry testleri: durum gecisleri, terfi kapisi, uyum dosyasi,
model karti, iki kisi kurali ve proje sinirlari.

Paylasimli `qa_models` fixture'i `test_live_evaluation.py` icindedir (iki gercek
egitim). Testler DOSYA SIRASIYLA calisir ve birbirinin durumunu kullanir.

    cd backend && .venv/bin/python -m pytest tests_live/test_live_registry.py -q
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from tests_live.conftest import Api, add_member, wait_job
from tests_live.test_live_evaluation import (
    DATASHEET_ANSWERS,
    DECLARATION_ANSWERS,
    _upload_dataset,
    base_model_id,
    classification_rows,
    create_suite,
    delete_checkpoints,
    ensure_models,
    harden,
    keep_checkpoints,
    run_evaluation,
    start_training,
)

STATUSES = {"measured", "declared", "derived", "missing", "out_of_scope"}
OVERRIDE = "QA canli testi: kanit kapisi bilerek gecildi."


@pytest.fixture(scope="session", autouse=True)
def _resilient_clients(admin: Api, researcher: Api, viewer: Api) -> None:
    harden(admin, researcher, viewer)


@pytest.fixture(scope="session")
def qa_models(
    request: pytest.FixtureRequest,
    researcher: Api,
    admin: Api,
    qa_project: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    models = ensure_models(researcher, qa_project)
    if not keep_checkpoints():
        request.addfinalizer(lambda: delete_checkpoints(admin, models))
    return models


def _status(api: Api, version_id: str, status: str, reason: str | None = None) -> Any:
    body: dict[str, Any] = {"status": status}
    if reason:
        body["override_reason"] = reason
    return api.post(f"/v1/model-versions/{version_id}/status", json=body)


def _gate(api: Api, version_id: str) -> dict[str, Any]:
    return api.ok(api.get(f"/v1/model-versions/{version_id}/promote-gate"))


def _dossier(api: Api, version_id: str) -> dict[str, Any]:
    return api.ok(api.get(f"/v1/model-versions/{version_id}/dossier"))


def _items(dossier: dict[str, Any]) -> dict[str, str]:
    return {item["id"]: item["status"] for item in dossier["items"]}


@pytest.fixture(scope="module")
def reg(
    researcher: Api, admin: Api, viewer: Api, qa_models: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    """v1 (egitimden) + ayni kosudan elle olusturulan v2. Viewer projeye uye."""
    project_id = qa_models["project_id"]
    v2 = researcher.ok(
        researcher.post(
            "/v1/model-versions",
            json={
                "fine_tuned_model_id": qa_models["clf_model_id"],
                "source_run_id": qa_models["clf_run_id"],
                "notes": "QA registry v2",
            },
        ),
        201,
    )
    researcher.ok(
        researcher.post(f"/v1/projects/{project_id}/members", json={"email": viewer.email}), 201
    )
    run = researcher.ok(researcher.get(f"/v1/runs/{qa_models['clf_run_id']}"))
    energy = ((run.get("resource_usage") or {}).get("energy")) or {}
    ctx: dict[str, Any] = {
        "project_id": project_id,
        "v1": qa_models["clf_version_id"],
        "v2": v2["id"],
        "v2_no": v2["version_no"],
        # Guc olcumu donanima bagli: Apple MPS vermez, NVIDIA NVML verir (DGX
        # Spark GB10'da olculdu, 2026-10-14). Beklentiler buna gore kurulur.
        "energy_measured": bool(energy.get("measured")),
    }
    yield ctx
    # Iki kisi kurali acik kalmasin.
    admin.put(
        f"/v1/projects/{project_id}/governance",
        json={"require_two_person": False, "quota_gpu_hours_month": None, "quota_storage_gb": None},
    )


def test_declarations_validation(researcher: Api, reg: dict[str, Any]) -> None:
    path = f"/v1/model-versions/{reg['v1']}/declarations"
    body = researcher.ok(researcher.get(path))
    assert {q["key"] for q in body["questions"]} >= {"intended_use", "acceptable_use_policy"}
    response = researcher.put(path, json={"answers": {"bilinmeyen": {"answer": "x"}}})
    assert response.status_code == 422 and "unknown_questionnaire_field" in response.text
    response = researcher.put(
        path, json={"answers": {"contact": {"answer": "", "not_applicable": True}}}
    )
    assert response.status_code == 422 and "not_applicable_requires_reason" in response.text


def test_dossier_before_completion(researcher: Api, reg: dict[str, Any]) -> None:
    for suite in researcher.ok(
        researcher.get("/v1/evaluation-suites", params={"project_id": reg["project_id"]})
    ):
        if suite["is_gold"]:
            researcher.ok(
                researcher.post(
                    f"/v1/evaluation-suites/{suite['id']}/gold", params={"is_gold": "false"}
                )
            )
    dossier = _dossier(researcher, reg["v2"])
    items = _items(dossier)
    reg["dossier_before"] = dossier["summary"]["counts"]
    assert dossier["summary"]["total"] == 15 == len(items)
    assert set(items.values()) <= STATUSES
    assert sum(dossier["summary"]["counts"].values()) == 15
    assert items["1a"] == items["1b"] == "missing"  # beyan yok
    assert items["2c"] == "missing"  # datasheet bos
    assert items["s2-2"] == items["s2-3"] == "out_of_scope"
    # Guc olculduyse 'olculdu', olculmediyse 'dayandirildi': kWh uydurulmaz.
    assert items["2e"] == ("measured" if reg["energy_measured"] else "derived")
    assert items["1d"] == "measured" and items["2d"] == "measured"
    assert not dossier["summary"]["complete"]

    gate = _gate(researcher, reg["v2"])
    assert gate["gold_suite_id"] is None
    assert gate["allowed"] is False and gate["requires_override"] is True
    assert "Uyum dosyasi eksik" in gate["reason"]
    assert set(gate["dossier"]["missing_items"]) == set(dossier["summary"]["missing_items"])


def test_status_transitions(researcher: Api, viewer: Api, reg: dict[str, Any]) -> None:
    v2 = reg["v2"]
    response = _status(researcher, v2, "promoted", OVERRIDE)
    assert response.status_code == 409 and "invalid_model_status_transition" in response.text
    for target in ("archived", "draft", "validated", "draft", "validated"):
        body = researcher.ok(_status(researcher, v2, target))
        assert body["status"] == target
    # Gozlemci (proje uyesi) okuyabilir ama durum degistiremez.
    assert viewer.get(f"/v1/model-versions/{v2}").status_code == 200
    assert _status(viewer, v2, "draft").status_code == 403
    assert _status(viewer, v2, "promoted", OVERRIDE).status_code == 403


def test_promote_requires_reason_when_dossier_incomplete(
    researcher: Api, admin: Api, reg: dict[str, Any]
) -> None:
    v1 = reg["v1"]
    researcher.ok(_status(researcher, v1, "validated"))
    response = _status(researcher, v1, "promoted")
    assert response.status_code == 409 and "promote_gate_override_required" in response.text
    body = researcher.ok(_status(researcher, v1, "promoted", OVERRIDE))
    assert body["status"] == "promoted" and body["promoted_at"]
    # Gerekce uyum dosyasinin terfi kaydina ve denetime duser.
    promotion = _dossier(researcher, v1)["promotion"]
    assert promotion["events"][0]["action"] == "model_version.promote_override"
    assert promotion["events"][0]["override_reason"] == OVERRIDE
    audit = admin.ok(admin.get("/v1/audit-logs", params={"object_id": v1, "limit": 20}))
    actions = [row["action"] for row in audit["items"]]
    assert "model_version.promote_override" in actions
    # Terfi edilmis versiyon geri 'validated' olamaz.
    response = _status(researcher, v1, "validated")
    assert response.status_code == 409


def test_gold_gate_blocks_unevaluated_candidate(
    researcher: Api, qa_models: dict[str, Any], reg: dict[str, Any]
) -> None:
    suite = create_suite(
        researcher,
        reg["project_id"],
        name="qa-reg-gold",
        task_type="text-classification",
        dataset_version_id=qa_models["clf_dataset_version_id"],
        metric_config={"split": "test", "compute_calibration": True},
        is_gold=True,
    )
    reg["gold_suite"] = suite
    suites = researcher.ok(
        researcher.get("/v1/evaluation-suites", params={"project_id": reg["project_id"]})
    )
    assert [s["id"] for s in suites if s["is_gold"]] == [suite["id"]]
    gate = _gate(researcher, reg["v2"])
    assert gate["gold_suite_id"] == suite["id"]
    assert gate["allowed"] is False and gate["requires_override"] is True
    assert "degerlendirilmemis" in gate["reason"]


def test_complete_dossier_and_equal_candidate_is_blocked(
    researcher: Api, qa_models: dict[str, Any], reg: dict[str, Any]
) -> None:
    researcher.ok(
        researcher.put(
            f"/v1/datasets/{qa_models['clf_dataset_id']}/datasheet",
            json={"answers": {k: {"answer": v} for k, v in DATASHEET_ANSWERS.items()}},
        )
    )
    researcher.ok(
        researcher.put(
            f"/v1/model-versions/{reg['v2']}/declarations",
            json={"answers": {k: {"answer": v} for k, v in DECLARATION_ANSWERS.items()}},
        )
    )
    suite_id = reg["gold_suite"]["id"]
    incumbent = run_evaluation(researcher, suite_id, reg["v1"])
    candidate = run_evaluation(researcher, suite_id, reg["v2"])
    assert incumbent["status"] == candidate["status"] == "completed"
    reg["gold_eval_seconds"] = candidate["_wall_seconds"]

    dossier = _dossier(researcher, reg["v2"])
    reg["dossier_after"] = dossier["summary"]["counts"]
    assert dossier["summary"]["complete"], dossier["summary"]["missing_items"]
    assert _items(dossier)["s2-1"] == "measured"
    assert _items(dossier)["1a"] == "declared"

    # Ayni checkpoint -> ayni metrik: "fark YOK", terfi gerekcesiz yapilamaz.
    gate = _gate(researcher, reg["v2"])
    comparison = gate["comparison"]
    assert comparison["incumbent_version_id"] == reg["v1"]
    assert comparison["delta"] == 0
    assert gate["allowed"] is False and gate["requires_override"] is True
    assert "fark YOK" in gate["reason"]
    assert comparison["latency"]["measured"] is True
    assert "significance" in comparison


def test_two_person_rule_flow(researcher: Api, admin: Api, reg: dict[str, Any]) -> None:
    project_id, v1, v2 = reg["project_id"], reg["v1"], reg["v2"]
    # Kurali yalnizca yonetici acar.
    body = {"require_two_person": True, "quota_gpu_hours_month": None, "quota_storage_gb": None}
    assert researcher.put(f"/v1/projects/{project_id}/governance", json=body).status_code == 403
    admin.ok(admin.put(f"/v1/projects/{project_id}/governance", json=body))

    # Dogrudan terfi reddedilir; sessizce istege cevrilmez.
    response = _status(researcher, v2, "promoted", OVERRIDE)
    assert response.status_code == 409 and "two_person_rule" in response.text

    # Gerekce gerektiren kapi icin gerekcesiz istek olusturulmaz.
    response = researcher.post(
        "/v1/approval-requests", json={"action": "model_version.promote", "model_version_id": v2}
    )
    assert response.status_code == 409 and "promote_gate_override_required" in response.text

    request = researcher.ok(
        researcher.post(
            "/v1/approval-requests",
            json={
                "action": "model_version.promote",
                "model_version_id": v2,
                "override_reason": OVERRIDE,
            },
        ),
        201,
    )
    assert request["status"] == "pending" and request["requested_by"] == researcher.email
    duplicate = researcher.post(
        "/v1/approval-requests",
        json={"action": "model_version.promote", "model_version_id": v2, "override_reason": "x"},
    )
    assert duplicate.status_code == 409 and "approval_already_pending" in duplicate.text

    # Kendi istegini onaylayamaz / reddedemez.
    own = researcher.post(f"/v1/approval-requests/{request['id']}/approve", json={})
    assert own.status_code == 403 and "self_approval_forbidden" in own.text
    own = researcher.post(f"/v1/approval-requests/{request['id']}/reject", json={"note": "x"})
    assert own.status_code == 403
    # Ret gerekcesiz olmaz.
    empty = admin.post(f"/v1/approval-requests/{request['id']}/reject", json={"note": " "})
    assert empty.status_code == 422 and "rejection_reason_required" in empty.text

    approved = admin.ok(
        admin.post(f"/v1/approval-requests/{request['id']}/approve", json={"note": "QA onay"})
    )
    assert approved["request"]["status"] == "executed"
    assert approved["request"]["decided_by"] == admin.email
    assert approved["result"]["status"] == "promoted"

    # Tek promoted kurali: onceki promoted versiyon arsivlendi.
    first = researcher.ok(researcher.get(f"/v1/model-versions/{v1}"))
    second = researcher.ok(researcher.get(f"/v1/model-versions/{v2}"))
    assert second["status"] == "promoted" and first["status"] == "archived"
    listing = researcher.ok(
        researcher.get(
            "/v1/model-versions", params={"project_id": project_id, "status": "promoted"}
        )
    )
    promoted_clf = [
        v for v in listing["items"] if v["fine_tuned_model_id"] == second["fine_tuned_model_id"]
    ]
    assert len(promoted_clf) == 1

    # Onaylanmis istek tekrar karar almaz.
    again = admin.post(f"/v1/approval-requests/{request['id']}/approve", json={})
    assert again.status_code == 409 and "approval_not_pending" in again.text

    listed = researcher.ok(
        researcher.get("/v1/approval-requests", params={"project_id": project_id})
    )
    assert any(item["id"] == request["id"] and item["status"] == "executed" for item in listed)
    promotion = _dossier(researcher, v2)["promotion"]
    assert promotion["events"] and promotion["events"][0]["actor"] == admin.email

    # Kural kapatilir.
    body["require_two_person"] = False
    admin.ok(admin.put(f"/v1/projects/{project_id}/governance", json=body))
    project = researcher.ok(researcher.get(f"/v1/projects/{project_id}"))
    assert project["require_two_person"] is False


def test_two_person_override_is_audited_as_override(admin: Api, reg: dict[str, Any]) -> None:
    audit = admin.ok(admin.get("/v1/audit-logs", params={"object_id": reg["v2"], "limit": 50}))
    actions = [row["action"] for row in audit["items"]]
    assert "model_version.promote" in actions or "model_version.promote_override" in actions
    assert "model_version.promote_override" in actions, actions


def test_publish_request_for_blocked_version_is_not_created(
    researcher: Api, admin: Api, qa_models: dict[str, Any], reg: dict[str, Any]
) -> None:
    """Kesin engelli versiyon icin yayin istegi OLUSTURULMAZ (Hub'a hic gidilmez)."""
    sft = qa_models["sft_version_id"]
    readiness = researcher.ok(researcher.get(f"/v1/exports/publish-readiness/{sft}"))
    assert readiness["can_publish"] is False, "guvenlik: hazir versiyonla yayin denenmez"
    codes = {b["code"] for b in readiness["blockers"] if b["severity"] == "error"}
    assert "dossier_incomplete" in codes
    response = researcher.post(
        "/v1/approval-requests",
        json={
            "action": "model_version.publish",
            "model_version_id": sft,
            "config": {"repo_id": "qa-akort/should-never-exist"},
        },
    )
    assert response.status_code == 409 and "dossier_incomplete" in response.text
    unknown = researcher.post(
        "/v1/approval-requests", json={"action": "model_version.delete", "model_version_id": sft}
    )
    assert unknown.status_code == 422 and "unknown_approval_action" in unknown.text


def test_dossier_markdown_download(researcher: Api, admin: Api, reg: dict[str, Any]) -> None:
    response = researcher.get(f"/v1/model-versions/{reg['v2']}/dossier.md")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert "attachment" in response.headers["content-disposition"]
    assert f"-v{reg['v2_no']}.md" in response.headers["content-disposition"]
    text = response.text
    assert text.startswith("# Teknik dosya - ")
    assert "## Ek XI maddeleri" in text and "## NIST AI RMF eslemesi" in text
    assert text.count("\n### ") == 15
    assert "**Dosya tam.**" in text
    assert "DAYANDIRILDI" in text and "KAPSAM DISI" in text
    assert "## Terfi kaydi" in text and admin.email in text
    audit = admin.ok(
        admin.get(
            "/v1/audit-logs",
            params={"object_id": reg["v2"], "action": "model_version.dossier_export"},
        )
    )
    assert audit["items"], "dosya indirme denetime yazilmali"


def test_model_card_content(researcher: Api, viewer: Api, reg: dict[str, Any]) -> None:
    card = researcher.ok(researcher.get(f"/v1/model-versions/{reg['v2']}/card"))
    text = card["generated_markdown"]
    assert "## Evaluation" in text
    assert "| Metric | Value | n | 95% CI | Method |" in text
    assert "Evaluation conditions: suite version `sv1-" in text
    if reg["energy_measured"]:
        assert "| Energy | " in text and " kWh (coverage " in text
        assert "| Energy | not measured" not in text
    else:
        assert "## Not measured" in text and "Enerji" in text
        assert "| Energy | not measured" in text
    assert "Training compute" in text
    assert "Base model license" in text
    assert "## License" in text
    # Duzenleme: etkin metin duzenlenmis olandir; gozlemci duzenleyemez.
    edited = researcher.ok(
        researcher.put(
            f"/v1/model-versions/{reg['v2']}/card",
            json={"edited_markdown": text + "\n\nQA notu."},
        )
    )
    assert edited["effective_markdown"].endswith("QA notu.")
    response = viewer.put(
        f"/v1/model-versions/{reg['v2']}/card", json={"edited_markdown": "gozlemci"}
    )
    assert response.status_code == 403


def test_model_card_baseline_table_is_readable(researcher: Api, reg: dict[str, Any]) -> None:
    """BUG-evalexp-3: baseline tablosu metrik / baseline / fark; ham sozluk yok."""
    card = researcher.ok(researcher.get(f"/v1/model-versions/{reg['v2']}/card"))
    text = card["generated_markdown"]
    section = text.split("Compared against baseline", 1)[1].split("\n\n", 2)[1]
    assert "| available | +1.0000 |" not in section
    assert "{'" not in section


def test_model_card_shows_max_steps(researcher: Api, reg: dict[str, Any]) -> None:
    """BUG-evalexp-18: 20 adimlik kosu kartta max_steps ile gorunur."""
    card = researcher.ok(researcher.get(f"/v1/model-versions/{reg['v1']}/card"))
    assert "| max_steps | `20` |" in card["generated_markdown"]


def test_archive_endpoint_requires_exact_name(
    admin: Api, researcher: Api, contributor: Api, qa_models: dict[str, Any], reg: dict[str, Any]
) -> None:
    response = admin.post(
        f"/v1/model-versions/{reg['v2']}/archive", json={"confirm_name": "yanlis ad"}
    )
    assert response.status_code == 422 and "confirmation_mismatch" in response.text
    # Arsiv `model:delete` ister: sahip ve bakimcida var, katkicida yok (RBAC, 0037).
    add_member(researcher, qa_models["project_id"], contributor)
    response = contributor.post(
        f"/v1/model-versions/{reg['v2']}/archive", json={"confirm_name": "x"}
    )
    assert response.status_code == 403


def test_ui_offers_validate_transition() -> None:
    """Kaynak incelemesi: ModelVersionPage yalnizca 'promoted' gonderir."""
    from pathlib import Path

    page = (
        Path(__file__).resolve().parents[2] / "frontend" / "src" / "pages" / "ModelVersionPage.tsx"
    ).read_text()
    assert "status: 'validated'" in page or "'validated'" in page


# --- Proje sinirlari (satir duzeyi yetki) -----------------------------------


@pytest.fixture(scope="module")
def foreign(admin: Api, researcher: Api, qa_models: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Arastirmacinin UYE OLMADIGI bir proje (yonetici acar) ve orada bir versiyon."""
    project = admin.ok(
        admin.post(
            "/v1/projects",
            json={"name": f"QA evalexp foreign {uuid.uuid4().hex[:6]}", "domain": "general"},
        ),
        201,
    )
    model = admin.ok(
        admin.post(
            "/v1/models",
            json={
                "project_id": project["id"],
                "name": "qa-foreign-model",
                "base_model_id": base_model_id(admin, "all-minilm-l6-v2"),
                "task_type": "text-classification",
                "modality": "text",
            },
        ),
        201,
    )
    version = admin.ok(
        admin.post(
            "/v1/model-versions",
            json={"fine_tuned_model_id": model["id"], "source_run_id": qa_models["clf_run_id"]},
        ),
        201,
    )
    assert researcher.get(f"/v1/model-versions/{version['id']}").status_code == 403
    yield {"project": project, "model": model, "version": version}
    admin.post(
        f"/v1/projects/{project['id']}/archive",
        json={"confirm_name": project["name"], "reason": "QA temizligi"},
    )


def test_unfiltered_listings_do_not_leak_foreign_projects(
    viewer: Api, foreign: dict[str, Any]
) -> None:
    models = viewer.ok(viewer.get("/v1/models", params={"limit": 200}))
    assert foreign["model"]["id"] not in {m["id"] for m in models["items"]}


def test_publish_readiness_requires_project_access(
    researcher: Api, foreign: dict[str, Any]
) -> None:
    response = researcher.get(f"/v1/exports/publish-readiness/{foreign['version']['id']}")
    assert response.status_code in (403, 404)


def test_evaluation_rejects_foreign_version(
    researcher: Api, qa_models: dict[str, Any], foreign: dict[str, Any]
) -> None:
    suite = create_suite(
        researcher,
        qa_models["project_id"],
        name="qa-idor-probe",
        task_type="text-classification",
        dataset_version_id=qa_models["clf_dataset_version_id"],
        metric_config={"split": "test", "max_samples": 5},
    )
    response = researcher.post(
        "/v1/evaluation-runs",
        json={"suite_id": suite["id"], "model_version_id": foreign["version"]["id"]},
    )
    assert response.status_code in (403, 404), response.text


def test_download_url_is_scoped_to_version(
    admin: Api, researcher: Api, qa_models: dict[str, Any], foreign: dict[str, Any]
) -> None:
    # Yabanci projede bir degerlendirme: tahmin dosyasi yalnizca o projeye aittir.
    suite = create_suite(
        admin,
        foreign["project"]["id"],
        name="qa-foreign-eval",
        task_type="text-classification",
        dataset_version_id=qa_models["clf_dataset_version_id"],
        metric_config={"split": "test", "max_samples": 5},
    )
    detail = run_evaluation(admin, suite["id"], foreign["version"]["id"], baseline="none")
    assert detail["status"] == "completed", detail.get("error_message")
    path = f"evaluations/{detail['id']}/predictions.jsonl"
    # Arastirmaci bu degerlendirmeyi okuyamaz ...
    assert researcher.get(f"/v1/evaluation-runs/{detail['id']}").status_code == 403
    # ... ama KENDI versiyonu uzerinden dosyasini indirebilir.
    response = researcher.get(
        f"/v1/model-versions/{qa_models['clf_version_id']}/download-url",
        params={"path": path, "bucket": "artifacts"},
    )
    assert response.status_code in (403, 404), response.text


def test_version_from_foreign_run_is_rejected(
    admin: Api, researcher: Api, qa_models: dict[str, Any], foreign: dict[str, Any]
) -> None:
    """Yonetici yabanci projede kucuk bir GERCEK egitim kosar; arastirmaci o kosuyu
    kendi modeline versiyon olarak baglamaya calisir."""
    project_id = foreign["project"]["id"]
    dataset = _upload_dataset(
        admin,
        project_id,
        name="qa-foreign-clf",
        task_type="text-classification",
        dataset_format="text-classification",
        rows=classification_rows()[:120],
        split={"train_ratio": 0.8, "validation_ratio": 0.1, "test_ratio": 0.1, "seed": 3},
    )
    job = start_training(
        admin,
        project_id,
        name="qa-foreign-train",
        template_key="text-classification",
        dataset_version_id=dataset["version_id"],
        base_key="all-minilm-l6-v2",
        config={"max_steps": 5, "per_device_batch_size": 16, "save_every_n_steps": 5},
        model_name="qa-foreign-trained",
    )
    done = wait_job(admin, job["id"], timeout=3600)
    foreign["run_id"] = done["run"]["id"]
    assert done["status"] == "completed", done.get("error_message")
    try:
        # Arastirmaci yabanci kosuyu goremez ...
        assert researcher.get(f"/v1/runs/{done['run']['id']}").status_code == 403
        # ... ama kendi modeline versiyon olarak baglayabiliyor mu?
        response = researcher.post(
            "/v1/model-versions",
            json={
                "fine_tuned_model_id": qa_models["clf_model_id"],
                "source_run_id": done["run"]["id"],
                "notes": "QA IDOR denemesi",
            },
        )
        if response.status_code == 201:
            stolen = response.json()
            files = researcher.ok(researcher.get(f"/v1/model-versions/{stolen['id']}/files"))
            weights = [f for f in files["files"] if f["name"].endswith(".safetensors")]
            foreign["exfiltrated"] = [f["path"] for f in weights]
            if weights:
                link = researcher.get(
                    f"/v1/model-versions/{stolen['id']}/download-url",
                    params={"path": weights[0]["path"], "bucket": weights[0]["bucket"]},
                )
                foreign["download_status"] = link.status_code
            # Kanit toplandi; baglanti arsivlenir.
            researcher.post(
                f"/v1/model-versions/{stolen['id']}/status", json={"status": "archived"}
            )
        assert response.status_code in (403, 404, 422), {
            "response": response.text[:300],
            "exfiltrated_weight_files": foreign.get("exfiltrated"),
            "presigned_download_status": foreign.get("download_status"),
        }
    finally:
        body = admin.ok(admin.get(f"/v1/runs/{done['run']['id']}/checkpoints"))
        items = body["items"] if isinstance(body, dict) else body
        for checkpoint in items:
            if not checkpoint.get("deleted_at"):
                admin.post(
                    f"/v1/checkpoints/{checkpoint['id']}/delete",
                    json={"confirm_name": f"step-{checkpoint['step']}", "reason": "QA temizligi"},
                )


# --- Silinmis checkpoint -----------------------------------------------------


def test_zz_deleted_checkpoint_blocks_export_and_publish(
    researcher: Api, admin: Api, qa_models: dict[str, Any]
) -> None:
    """Son test: agirliklar silinir (disk) ve engeller dogrulanir.

    Canli versiyonun agirligi silinemez; versiyon arsivlenir, en iyi checkpoint
    acik onayla (`allow_best`) silinir. Sonra export, yayin ve degerlendirme
    "checkpoint silinmis" ile reddedilmeli.

    `AKORT_QA_KEEP_CHECKPOINTS=1` ile atlanir (gelistirme sirasinda yeniden
    kullanmak icin).
    """
    if keep_checkpoints():
        pytest.skip("checkpoint'ler korunuyor")
    delete_checkpoints(admin, qa_models)
    version = qa_models["sft_version_id"]
    detail = researcher.ok(researcher.get(f"/v1/model-versions/{version}"))
    source = detail["source_checkpoint_id"]
    listing = admin.ok(admin.get(f"/v1/runs/{qa_models['sft_run_id']}/checkpoints"))
    rows = listing["items"] if isinstance(listing, dict) else listing
    step = next(row["step"] for row in rows if row["id"] == source)
    confirm = {"confirm_name": f"step-{step}", "reason": "QA: arsivli versiyonun alani"}

    # Canli versiyonun agirligi silinmez (acik onayla bile).
    refused = admin.post(
        f"/v1/checkpoints/{source}/delete", params={"allow_best": "true"}, json=confirm
    )
    assert refused.status_code == 409 and refused.json()["code"] == "checkpoint_in_use"
    # Versiyon arsivlenince engel kalkar; en iyi checkpoint yalnizca acik onayla.
    admin.ok(
        admin.post(
            f"/v1/model-versions/{version}/archive",
            json={"confirm_name": f"{detail['model_name']} v{detail['version_no']}"},
        )
    )
    best = admin.post(f"/v1/checkpoints/{source}/delete", json=confirm)
    assert best.status_code == 409 and best.json()["code"] == "checkpoint_best"
    admin.ok(
        admin.post(f"/v1/checkpoints/{source}/delete", params={"allow_best": "true"}, json=confirm)
    )

    readiness = researcher.ok(researcher.get(f"/v1/exports/publish-readiness/{version}"))
    codes = {b["code"] for b in readiness["blockers"]}
    assert readiness["can_publish"] is False and "no_source_checkpoint" in codes
    response = researcher.post(
        "/v1/exports",
        json={"model_version_id": version, "target": "adapter-only", "config": {}},
    )
    assert response.status_code == 409 and "checkpoint_deleted" in response.text
    response = researcher.post(
        "/v1/exports",
        json={
            "model_version_id": version,
            "target": "huggingface-hub",
            "config": {"repo_id": "qa-akort-never/never"},
        },
    )
    assert response.status_code == 409
    files = researcher.ok(researcher.get(f"/v1/model-versions/{version}/files"))
    assert all(f["artifact_type"] != "checkpoint" for f in files["files"])
    # Degerlendirme de tiklama aninda reddedilir (kuyruga girmez).
    sft_suite = create_suite(
        researcher,
        qa_models["project_id"],
        name="qa-deleted-ckpt",
        task_type="llm-sft",
        dataset_version_id=qa_models["sft_dataset_version_id"],
        metric_config={"split": "test", "max_samples": 2},
    )
    response = researcher.post(
        "/v1/evaluation-runs", json={"suite_id": sft_suite["id"], "model_version_id": version}
    )
    assert response.status_code == 409 and "checkpoint_deleted" in response.text
