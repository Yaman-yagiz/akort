"""The compliance dossier (Annex XI + NIST AI RMF) and the evidence gate.

These tests show that the dossier does not mix MEASUREMENT with DECLARATION,
does not hide what is missing, and that the gate does not allow promotion or
publication with an incomplete dossier.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_registry import _complete_dossier, _gold_suite_with_result, _make_real_run

pytestmark = [pytest.mark.integration, requires_docker]


async def _dossier(client: Any, headers: dict[str, str], version_id: str) -> dict[str, Any]:
    response = await client.get(f"/api/v1/model-versions/{version_id}/dossier", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _item(dossier: dict[str, Any], item_id: str) -> dict[str, Any]:
    return next(item for item in dossier["items"] if item["id"] == item_id)


async def test_an_empty_record_names_every_gap_instead_of_hiding_it(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A version without a declaration or data record: missing items are listed BY NAME."""
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    dossier = await _dossier(client, researcher_headers, created["version_id"])

    assert dossier["summary"]["complete"] is False
    missing = set(dossier["summary"]["missing_items"])
    assert {"1a", "1b", "2c", "s2-1"} <= missing
    assert _item(dossier, "1a")["gaps"] == ["declarations.intended_use"]
    # Out-of-scope items are NOT counted as missing, but their reason is written down.
    for item_id in ("s2-2", "s2-3"):
        item = _item(dossier, item_id)
        assert item["status"] == "out_of_scope"
        assert item["summary"]
    # The summary is an ASCII Turkish fallback; the UI builds it in its own language
    # from the coded sentences.
    assert _item(dossier, "1a")["summary_parts"] == [{"code": "intended_use_missing", "params": {}}]
    assert _item(dossier, "s2-2")["summary_parts"][0]["code"] == "red_teaming_out_of_scope"
    for item in dossier["items"]:
        assert item["summary_parts"], f"{item['id']}: no coded summary"


async def test_a_complete_record_fills_every_item_except_the_out_of_scope_ones(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The phase's acceptance criterion: the in-scope items of Annex XI are filled."""
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    await _gold_suite_with_result(seeded["project_id"], created["version_id"], 0.8)
    await _complete_dossier(created["version_id"], seeded["base_model_id"])
    dossier = await _dossier(client, researcher_headers, created["version_id"])

    assert dossier["summary"]["complete"] is True, dossier["summary"]
    statuses = {item["id"]: item["status"] for item in dossier["items"]}
    assert statuses["s2-2"] == statuses["s2-3"] == "out_of_scope"
    in_scope = {k: v for k, v in statuses.items() if v != "out_of_scope"}
    assert "missing" not in in_scope.values()
    # Measurement and declaration DO NOT MIX.
    assert statuses["1b"] == "declared"
    assert statuses["1d"] == "measured"
    assert statuses["2d"] == "measured"


async def test_unmeasured_energy_is_based_on_compute_not_invented(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Annex XI 2(e): if energy is unknown it may be based on computational resources.

    Without power telemetry NO kWh figure is MADE UP; the item is marked
    "based on" and points to 2(d).
    """
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    dossier = await _dossier(client, researcher_headers, created["version_id"])
    energy = _item(dossier, "2e")
    assert energy["status"] == "derived"
    assert energy["details"]["basis"] == "compute_resources"
    assert energy["details"]["energy"]["kwh"] is None


async def test_measured_power_makes_energy_a_measurement(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from datetime import timedelta

    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.infra import ComputeNode
    from app.models.training import GpuTelemetry
    from sqlalchemy import select

    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    start = utcnow()
    async with session_scope() as session:
        node = (await session.execute(select(ComputeNode).limit(1))).scalar_one()
        # 120 s run, 100 W at 5 s intervals: 120 * 100 / 3600 = 3.333 Wh.
        for second in range(0, 125, 5):
            session.add(
                GpuTelemetry(
                    node_id=node.id,
                    run_id=uuid.UUID(created["run_id"]),
                    ts=start + timedelta(seconds=second),
                    vram_used_mb=1000,
                    vram_total_mb=8000,
                    power_watts=100.0,
                )
            )
    dossier = await _dossier(client, researcher_headers, created["version_id"])
    energy = _item(dossier, "2e")
    assert energy["status"] == "measured"
    assert energy["details"]["wh"] == pytest.approx(3.3333, abs=0.01)


async def test_an_incomplete_dossier_blocks_promotion(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """The gate used NOT to apply at all if no gold set was defined.

    Promotion happened without asking for any evidence. Now an incomplete dossier
    blocks promotion; it can be overridden with a reason and the reason goes into
    the dossier's promotion record.
    """
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    version_id = created["version_id"]
    await client.post(
        f"/api/v1/model-versions/{version_id}/status",
        json={"status": "validated"},
        headers=researcher_headers,
    )
    gate = (
        await client.get(
            f"/api/v1/model-versions/{version_id}/promote-gate", headers=researcher_headers
        )
    ).json()
    assert gate["allowed"] is False
    assert gate["requires_override"] is True
    assert "1a" in gate["dossier"]["missing_items"]
    # The reason also comes as coded sentences; the last sentence is the dossier's gap.
    last = gate["reason_parts"][-1]
    assert last["code"] == "dossier_incomplete"
    assert "1a" in last["params"]["missing_items"]

    blocked = await client.post(
        f"/api/v1/model-versions/{version_id}/status",
        json={"status": "promoted"},
        headers=admin_headers,
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == "promote_gate_override_required"

    reason = "Pilot icin bilincli karar; beyanlar hafta icinde tamamlanacak."
    overridden = await client.post(
        f"/api/v1/model-versions/{version_id}/status",
        json={"status": "promoted", "override_reason": reason},
        headers=admin_headers,
    )
    assert overridden.status_code == 200, overridden.text

    dossier = await _dossier(client, researcher_headers, version_id)
    events = dossier["promotion"]["events"]
    assert events and events[0]["action"] == "model_version.promote_override"
    assert events[0]["override_reason"] == reason


async def test_declarations_and_datasheet_close_their_gaps(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    version_id = created["version_id"]

    response = await client.put(
        f"/api/v1/model-versions/{version_id}/declarations",
        json={
            "answers": {
                "intended_use": {"answer": "SOC log siniflandirmasi"},
                "acceptable_use_policy": {"answer": "Insan onayi olmadan engelleme yapilamaz."},
            }
        },
        headers=researcher_headers,
    )
    assert response.status_code == 200, response.text
    assert response.json()["completeness"]["complete"] is True

    dossier = await _dossier(client, researcher_headers, version_id)
    assert _item(dossier, "1a")["status"] == "declared"
    assert _item(dossier, "1b")["status"] == "declared"
    # The declared text is a human's sentence: it has no code and is not translated.
    policy = _item(dossier, "1b")
    assert policy["summary"] == "Insan onayi olmadan engelleme yapilamaz."
    assert policy["summary_parts"] == []
    # The question section's stable key; the UI builds the heading from it.
    sections = {q["key"]: q["section_key"] for q in response.json()["questions"]}
    assert sections["intended_use"] == "use"
    assert sections["contact"] == "accountability"


async def test_an_unknown_field_is_refused_not_silently_dropped(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """If it were silently dropped the user would think their answer was saved."""
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    response = await client.put(
        f"/api/v1/model-versions/{created['version_id']}/declarations",
        json={"answers": {"marketing_copy": {"answer": "en iyi model"}}},
        headers=researcher_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "unknown_questionnaire_field"


async def test_not_applicable_needs_a_reason(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A "not applicable" without a reason would be a shortcut to skip a required field."""
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    response = await client.put(
        f"/api/v1/model-versions/{created['version_id']}/declarations",
        json={"answers": {"acceptable_use_policy": {"not_applicable": True}}},
        headers=researcher_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "not_applicable_requires_reason"


async def test_the_datasheet_keeps_measured_and_declared_apart(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from .test_api_labeling import _ready_classification_dataset

    project_id = str(seeded["project_id"])
    version_id = await _ready_classification_dataset(client, researcher_headers, project_id)
    dataset_id = (
        await client.get(f"/api/v1/dataset-versions/{version_id}", headers=researcher_headers)
    ).json()["dataset_id"]

    sheet = (
        await client.get(f"/api/v1/datasets/{dataset_id}/datasheet", headers=researcher_headers)
    ).json()
    assert sheet["completeness"]["complete"] is False
    # The measured half is filled even without a declaration.
    assert sheet["measured"]["row_count"] == 100
    assert sheet["measured"]["leakage"]["measured"] is True

    updated = await client.put(
        f"/api/v1/datasets/{dataset_id}/datasheet",
        json={
            "answers": {
                "consent": {
                    "answer": "Sentetik veri; kisisel veri icermiyor.",
                    "not_applicable": True,
                }
            }
        },
        headers=researcher_headers,
    )
    assert updated.status_code == 200, updated.text
    consent = next(q for q in updated.json()["questions"] if q["key"] == "consent")
    assert consent["not_applicable"] is True
    assert consent["section_key"] == "collection"
    assert consent["section"] == "Collection process"
    assert "consent" not in updated.json()["completeness"]["missing"]


async def test_the_markdown_download_is_recorded(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """The dossier is a document that leaves the system; who took it is recorded."""
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    response = await client.get(
        f"/api/v1/model-versions/{created['version_id']}/dossier.md",
        headers=researcher_headers,
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    body = response.text
    assert "Annex XI items" in body
    assert "NIST AI RMF" in body
    assert "MISSING" in body

    audit = (
        await client.get(
            "/api/v1/audit-logs",
            params={"action": "model_version.dossier_export"},
            headers=admin_headers,
        )
    ).json()
    items = audit.get("items") if isinstance(audit, dict) else audit
    assert any(row.get("object_id") == created["version_id"] for row in items or [])


async def test_the_json_export_is_recorded_like_the_markdown(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """The UI builds the Markdown in its own language from this; the download is still recorded."""
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    version_id = created["version_id"]
    exported = await client.get(
        f"/api/v1/model-versions/{version_id}/dossier/export", headers=researcher_headers
    )
    assert exported.status_code == 200, exported.text
    viewed = await client.get(
        f"/api/v1/model-versions/{version_id}/dossier", headers=researcher_headers
    )
    body, same = exported.json(), viewed.json()
    body.pop("generated_at"), same.pop("generated_at")
    assert body == same
    assert all("summary_parts" in item for item in body["items"])

    audit = (
        await client.get(
            "/api/v1/audit-logs",
            params={"action": "model_version.dossier_export"},
            headers=admin_headers,
        )
    ).json()
    items = audit.get("items") if isinstance(audit, dict) else audit
    rows = [row for row in items or [] if row.get("object_id") == version_id]
    assert any((row.get("detail") or {}).get("format") == "json" for row in rows), rows
