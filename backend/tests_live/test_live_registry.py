"""Live registry tests: status transitions, promotion gate, compliance dossier,
model card, two-person rule and project boundaries.

The shared `qa_models` fixture lives in `test_live_evaluation.py` (two real
trainings). The tests run IN FILE ORDER and use each other's state.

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
    """v1 (from training) + v2 created by hand from the same run. The viewer is a project member."""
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
        # Power measurement depends on the hardware: Apple MPS does not provide it, NVIDIA NVML
        # does (measured on DGX Spark GB10, 2026-10-14). The expectations are built from it.
        "energy_measured": bool(energy.get("measured")),
    }
    yield ctx
    # Do not leave the two-person rule enabled.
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
    assert items["1a"] == items["1b"] == "missing"  # no declaration
    assert items["2c"] == "missing"  # datasheet empty
    assert items["s2-2"] == items["s2-3"] == "out_of_scope"
    # 'measured' if power was measured, otherwise 'derived': kWh is not made up.
    assert items["2e"] == ("measured" if reg["energy_measured"] else "derived")
    assert items["1d"] == "measured" and items["2d"] == "measured"
    assert not dossier["summary"]["complete"]

    gate = _gate(researcher, reg["v2"])
    assert gate["gold_suite_id"] is None
    assert gate["allowed"] is False and gate["requires_override"] is True
    assert "compliance dossier is incomplete" in gate["reason"]
    assert set(gate["dossier"]["missing_items"]) == set(dossier["summary"]["missing_items"])


def test_status_transitions(researcher: Api, viewer: Api, reg: dict[str, Any]) -> None:
    v2 = reg["v2"]
    response = _status(researcher, v2, "promoted", OVERRIDE)
    assert response.status_code == 409 and "invalid_model_status_transition" in response.text
    for target in ("archived", "draft", "validated", "draft", "validated"):
        body = researcher.ok(_status(researcher, v2, target))
        assert body["status"] == target
    # The viewer (project member) can read but cannot change the status.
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
    # The justification lands in the dossier's promotion record and in the audit log.
    promotion = _dossier(researcher, v1)["promotion"]
    assert promotion["events"][0]["action"] == "model_version.promote_override"
    assert promotion["events"][0]["override_reason"] == OVERRIDE
    audit = admin.ok(admin.get("/v1/audit-logs", params={"object_id": v1, "limit": 20}))
    actions = [row["action"] for row in audit["items"]]
    assert "model_version.promote_override" in actions
    # A promoted version cannot go back to 'validated'.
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
    assert "has not been evaluated" in gate["reason"]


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

    # Same checkpoint -> same metric: "NO difference", no promotion without a reason.
    gate = _gate(researcher, reg["v2"])
    comparison = gate["comparison"]
    assert comparison["incumbent_version_id"] == reg["v1"]
    assert comparison["delta"] == 0
    assert gate["allowed"] is False and gate["requires_override"] is True
    assert "NO difference" in gate["reason"]
    assert comparison["latency"]["measured"] is True
    assert "significance" in comparison


def test_two_person_rule_flow(researcher: Api, admin: Api, reg: dict[str, Any]) -> None:
    project_id, v1, v2 = reg["project_id"], reg["v1"], reg["v2"]
    # Only an admin enables the rule.
    body = {"require_two_person": True, "quota_gpu_hours_month": None, "quota_storage_gb": None}
    assert researcher.put(f"/v1/projects/{project_id}/governance", json=body).status_code == 403
    admin.ok(admin.put(f"/v1/projects/{project_id}/governance", json=body))

    # A direct promotion is rejected; it is not silently turned into a request.
    response = _status(researcher, v2, "promoted", OVERRIDE)
    assert response.status_code == 409 and "two_person_rule" in response.text

    # For a gate that needs a justification, no request is created without one.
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

    # Cannot approve / reject one's own request.
    own = researcher.post(f"/v1/approval-requests/{request['id']}/approve", json={})
    assert own.status_code == 403 and "self_approval_forbidden" in own.text
    own = researcher.post(f"/v1/approval-requests/{request['id']}/reject", json={"note": "x"})
    assert own.status_code == 403
    # A rejection needs a reason.
    empty = admin.post(f"/v1/approval-requests/{request['id']}/reject", json={"note": " "})
    assert empty.status_code == 422 and "rejection_reason_required" in empty.text

    approved = admin.ok(
        admin.post(f"/v1/approval-requests/{request['id']}/approve", json={"note": "QA onay"})
    )
    assert approved["request"]["status"] == "executed"
    assert approved["request"]["decided_by"] == admin.email
    assert approved["result"]["status"] == "promoted"

    # Single promoted rule: the previously promoted version was archived.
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

    # An approved request does not take a second decision.
    again = admin.post(f"/v1/approval-requests/{request['id']}/approve", json={})
    assert again.status_code == 409 and "approval_not_pending" in again.text

    listed = researcher.ok(
        researcher.get("/v1/approval-requests", params={"project_id": project_id})
    )
    assert any(item["id"] == request["id"] and item["status"] == "executed" for item in listed)
    promotion = _dossier(researcher, v2)["promotion"]
    assert promotion["events"] and promotion["events"][0]["actor"] == admin.email

    # The rule is turned off.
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
    """No publish request is CREATED for a hard-blocked version (the Hub is never contacted)."""
    sft = qa_models["sft_version_id"]
    readiness = researcher.ok(researcher.get(f"/v1/exports/publish-readiness/{sft}"))
    assert readiness["can_publish"] is False, "safety: publishing is not tried with a ready version"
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
    assert text.startswith("# Technical file - ")
    assert "## Annex XI items" in text and "## NIST AI RMF mapping" in text
    assert text.count("\n### ") == 15
    assert "**Dossier complete.**" in text
    assert "DERIVED" in text and "OUT OF SCOPE" in text
    assert "## Promotion record" in text and admin.email in text
    audit = admin.ok(
        admin.get(
            "/v1/audit-logs",
            params={"object_id": reg["v2"], "action": "model_version.dossier_export"},
        )
    )
    assert audit["items"], "a file download must be written to the audit log"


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
        assert "## Not measured" in text and "Energy" in text
        assert "| Energy | not measured" in text
    assert "Training compute" in text
    assert "Base model license" in text
    assert "## License" in text
    # Editing: the effective text is the edited one; the viewer cannot edit.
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
    """BUG-evalexp-3: the baseline table is metric / baseline / delta; no raw dict."""
    card = researcher.ok(researcher.get(f"/v1/model-versions/{reg['v2']}/card"))
    text = card["generated_markdown"]
    section = text.split("Compared against baseline", 1)[1].split("\n\n", 2)[1]
    assert "| available | +1.0000 |" not in section
    assert "{'" not in section


def test_model_card_shows_max_steps(researcher: Api, reg: dict[str, Any]) -> None:
    """BUG-evalexp-18: a 20-step run shows up on the card with max_steps."""
    card = researcher.ok(researcher.get(f"/v1/model-versions/{reg['v1']}/card"))
    assert "| max_steps | `20` |" in card["generated_markdown"]


def test_archive_endpoint_requires_exact_name(
    admin: Api, researcher: Api, contributor: Api, qa_models: dict[str, Any], reg: dict[str, Any]
) -> None:
    response = admin.post(
        f"/v1/model-versions/{reg['v2']}/archive", json={"confirm_name": "yanlis ad"}
    )
    assert response.status_code == 422 and "confirmation_mismatch" in response.text
    # Archive requires `model:delete`: owner and maintainer have it, contributor does not
    # (RBAC, 0037).
    add_member(researcher, qa_models["project_id"], contributor)
    response = contributor.post(
        f"/v1/model-versions/{reg['v2']}/archive", json={"confirm_name": "x"}
    )
    assert response.status_code == 403


def test_ui_offers_validate_transition() -> None:
    """Source check: ModelVersionPage sends only 'promoted'."""
    from pathlib import Path

    page = (
        Path(__file__).resolve().parents[2] / "frontend" / "src" / "pages" / "ModelVersionPage.tsx"
    ).read_text()
    assert "status: 'validated'" in page or "'validated'" in page


# --- Project boundaries (row-level authorization) ----------------------------


@pytest.fixture(scope="module")
def foreign(admin: Api, researcher: Api, qa_models: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """A project the researcher is NOT A MEMBER of (created by the admin) and a version in it."""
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
    # An evaluation in a foreign project: the predictions file belongs only to that project.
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
    # The researcher cannot read this evaluation ...
    assert researcher.get(f"/v1/evaluation-runs/{detail['id']}").status_code == 403
    # ... but can it download the file through ITS OWN version?
    response = researcher.get(
        f"/v1/model-versions/{qa_models['clf_version_id']}/download-url",
        params={"path": path, "bucket": "artifacts"},
    )
    assert response.status_code in (403, 404), response.text


def test_version_from_foreign_run_is_rejected(
    admin: Api, researcher: Api, qa_models: dict[str, Any], foreign: dict[str, Any]
) -> None:
    """The admin runs a small REAL training in a foreign project; the researcher tries to
    attach that run to their own model as a version."""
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
        # The researcher cannot see the foreign run ...
        assert researcher.get(f"/v1/runs/{done['run']['id']}").status_code == 403
        # ... but can they attach it to their own model as a version?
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
            # Evidence collected; the link is archived.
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


# --- Deleted checkpoint ------------------------------------------------------


def test_zz_deleted_checkpoint_blocks_export_and_publish(
    researcher: Api, admin: Api, qa_models: dict[str, Any]
) -> None:
    """Last test: the weights are deleted (disk) and the blocks are verified.

    The weights of a live version cannot be deleted; the version is archived, the best
    checkpoint is deleted with explicit approval (`allow_best`). Then export, publish and
    evaluation must be rejected with "checkpoint deleted".

    Skipped with `AKORT_QA_KEEP_CHECKPOINTS=1` (to reuse them during
    development).
    """
    if keep_checkpoints():
        pytest.skip("the checkpoints are protected")
    delete_checkpoints(admin, qa_models)
    version = qa_models["sft_version_id"]
    detail = researcher.ok(researcher.get(f"/v1/model-versions/{version}"))
    source = detail["source_checkpoint_id"]
    listing = admin.ok(admin.get(f"/v1/runs/{qa_models['sft_run_id']}/checkpoints"))
    rows = listing["items"] if isinstance(listing, dict) else listing
    step = next(row["step"] for row in rows if row["id"] == source)
    confirm = {"confirm_name": f"step-{step}", "reason": "QA: arsivli versiyonun alani"}

    # The weights of a live version are not deleted (not even with explicit approval).
    refused = admin.post(
        f"/v1/checkpoints/{source}/delete", params={"allow_best": "true"}, json=confirm
    )
    assert refused.status_code == 409 and refused.json()["code"] == "checkpoint_in_use"
    # Once the version is archived the block is lifted; the best checkpoint only with approval.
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
    # Evaluation is also rejected at click time (it does not enter the queue).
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
