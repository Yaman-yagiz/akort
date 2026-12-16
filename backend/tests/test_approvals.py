"""Iki kisi kurali: istek sahibi kendi istegini onaylayamaz."""

from __future__ import annotations

from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_registry import _complete_dossier, _gold_suite_with_result, _make_real_run

pytestmark = [pytest.mark.integration, requires_docker]


async def _governed_version(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any], *, complete: bool = True
) -> str:
    project_id = str(seeded["project_id"])
    response = await client.put(
        f"/api/v1/projects/{project_id}/governance",
        json={"require_two_person": True},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    if complete:
        await _gold_suite_with_result(seeded["project_id"], created["version_id"], 0.8)
        await _complete_dossier(created["version_id"], seeded["base_model_id"])
    return str(created["version_id"])


async def _drop_declarations(version_id: str) -> None:
    import uuid

    from app.db.session import session_scope
    from app.models.model import ModelVersion
    from sqlalchemy import select

    async with session_scope() as session:
        version = (
            await session.execute(
                select(ModelVersion).where(ModelVersion.id == uuid.UUID(version_id))
            )
        ).scalar_one()
        version.declarations_json = {}


async def _off(client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]) -> None:
    await client.put(
        f"/api/v1/projects/{seeded['project_id']}/governance",
        json={"require_two_person": False},
        headers=admin_headers,
    )


async def test_direct_promotion_is_refused_not_silently_converted(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """Uc cagrildiginda soyledigi seyden baska bir sey YAPMAZ."""
    version_id = await _governed_version(client, admin_headers, seeded)
    try:
        response = await client.post(
            f"/api/v1/model-versions/{version_id}/status",
            json={"status": "promoted"},
            headers=researcher_headers,
        )
        assert response.status_code == 409
        assert response.json()["code"] == "two_person_rule"
        detail = (
            await client.get(f"/api/v1/model-versions/{version_id}", headers=researcher_headers)
        ).json()
        assert detail["status"] != "promoted"
    finally:
        await _off(client, admin_headers, seeded)


async def test_the_requester_cannot_approve_but_someone_else_can(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    version_id = await _governed_version(client, admin_headers, seeded)
    try:
        # Taslak versiyon icin istek OLUSTURULMAZ: asla yurutulemezdi.
        draft = await client.post(
            "/api/v1/approval-requests",
            json={"action": "model_version.promote", "model_version_id": version_id},
            headers=researcher_headers,
        )
        assert draft.status_code == 409
        assert draft.json()["code"] == "invalid_model_status_transition"

        await client.post(
            f"/api/v1/model-versions/{version_id}/status",
            json={"status": "validated"},
            headers=researcher_headers,
        )
        created = await client.post(
            "/api/v1/approval-requests",
            json={"action": "model_version.promote", "model_version_id": version_id},
            headers=researcher_headers,
        )
        assert created.status_code == 201, created.text
        request_id = created.json()["id"]

        again = await client.post(
            "/api/v1/approval-requests",
            json={"action": "model_version.promote", "model_version_id": version_id},
            headers=researcher_headers,
        )
        assert again.status_code == 409
        assert again.json()["code"] == "approval_already_pending"

        own = await client.post(
            f"/api/v1/approval-requests/{request_id}/approve", json={}, headers=researcher_headers
        )
        assert own.status_code == 403
        # Katkici onaylayamaz (`model:approve` yok); onaylama yetkisi olsa da
        # kendi istegini onaylayamaz (dort goz).
        assert own.json()["code"] == "permission_denied"
        await _set_member_role(
            client, admin_headers, seeded, "researcher@example.com", "maintainer"
        )
        try:
            own = await client.post(
                f"/api/v1/approval-requests/{request_id}/approve",
                json={},
                headers=researcher_headers,
            )
            assert own.status_code == 403
            assert own.json()["code"] == "self_approval_forbidden"
        finally:
            await _set_member_role(
                client, admin_headers, seeded, "researcher@example.com", "contributor"
            )

        approved = await client.post(
            f"/api/v1/approval-requests/{request_id}/approve",
            json={"note": "Dosya tam, gold set gecti."},
            headers=admin_headers,
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["request"]["status"] == "executed"
        detail = (
            await client.get(f"/api/v1/model-versions/{version_id}", headers=researcher_headers)
        ).json()
        assert detail["status"] == "promoted"
    finally:
        await _off(client, admin_headers, seeded)


async def test_a_gate_failure_at_approval_time_is_recorded_not_lost(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """Kapi onay aninda duserse istek FAILED kalir.

    Hata dogrudan yukseltilseydi rollback FAILED durumunu da silerdi ve
    istek sonsuza kadar "bekliyor" gorunurdu - bu depoda daha once gorulen
    islem kapsami hatasi.
    """
    version_id = await _governed_version(client, admin_headers, seeded)
    try:
        await client.post(
            f"/api/v1/model-versions/{version_id}/status",
            json={"status": "validated"},
            headers=researcher_headers,
        )
        created = await client.post(
            "/api/v1/approval-requests",
            json={"action": "model_version.promote", "model_version_id": version_id},
            headers=researcher_headers,
        )
        assert created.status_code == 201, created.text
        request_id = created.json()["id"]
        # Istek ile onay arasinda uyum dosyasi eksildi: beyanlar silindi.
        await _drop_declarations(version_id)
        approved = await client.post(
            f"/api/v1/approval-requests/{request_id}/approve", json={}, headers=admin_headers
        )
        assert approved.status_code == 409
        assert approved.json()["code"] == "promote_gate_override_required"
        listed = (
            await client.get(
                "/api/v1/approval-requests",
                params={"project_id": str(seeded["project_id"]), "object_id": version_id},
                headers=admin_headers,
            )
        ).json()
        assert listed[0]["status"] == "failed"
        assert listed[0]["result"]["error"] == "promote_gate_override_required"
    finally:
        await _off(client, admin_headers, seeded)


async def test_a_rejection_needs_a_reason(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    version_id = await _governed_version(client, admin_headers, seeded)
    try:
        await client.post(
            f"/api/v1/model-versions/{version_id}/status",
            json={"status": "validated"},
            headers=researcher_headers,
        )
        request_id = (
            await client.post(
                "/api/v1/approval-requests",
                json={"action": "model_version.promote", "model_version_id": version_id},
                headers=researcher_headers,
            )
        ).json()["id"]
        bare = await client.post(
            f"/api/v1/approval-requests/{request_id}/reject", json={}, headers=admin_headers
        )
        assert bare.status_code == 422
        rejected = await client.post(
            f"/api/v1/approval-requests/{request_id}/reject",
            json={"note": "Degerlendirme eski set surumunde."},
            headers=admin_headers,
        )
        assert rejected.json()["status"] == "rejected"
    finally:
        await _off(client, admin_headers, seeded)


async def test_publishing_also_needs_four_eyes(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    version_id = await _governed_version(client, admin_headers, seeded)
    try:
        response = await client.post(
            "/api/v1/exports",
            json={
                "model_version_id": version_id,
                "target": "huggingface-hub",
                "config": {"repo_id": "test/kosu"},
            },
            headers=researcher_headers,
        )
        assert response.status_code == 409
        assert response.json()["code"] == "two_person_rule"
    finally:
        await _off(client, admin_headers, seeded)


async def test_only_an_admin_can_change_the_rule(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Kurali, kuralin bagladigi kisi kapatamaz."""
    response = await client.put(
        f"/api/v1/projects/{seeded['project_id']}/governance",
        json={"require_two_person": False},
        headers=researcher_headers,
    )
    assert response.status_code == 403


async def test_approvals_cannot_be_made_with_an_api_token(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Bir CI hattinin kendi istegini token'la onaylamasi kurali bosa cikarirdi."""
    token = (
        await client.post(
            "/api/v1/api-tokens",
            json={"name": "ci-onay", "scopes": ["read", "models:write"], "lifetime_days": 5},
            headers=admin_headers,
        )
    ).json()["token"]
    response = await client.get(
        "/api/v1/approval-requests",
        params={"project_id": str(seeded["project_id"])},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 403
    assert response.json()["code"] == "api_token_not_allowed"


async def test_a_request_that_could_never_run_is_not_created(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """Canli dogrulamada kesin engelli bir versiyon icin yayin istegi
    olusturulabiliyordu; onaylayan kisi ancak onayladiginda "yayinlanamaz"
    ogreniyordu. Istek, yurutmenin uygulayacagi denetimleri ONCEDEN uygular."""
    version_id = await _governed_version(client, admin_headers, seeded, complete=False)
    try:
        await client.post(
            f"/api/v1/model-versions/{version_id}/status",
            json={"status": "validated"},
            headers=researcher_headers,
        )
        # Uyum dosyasi eksik: kapi gerekce ister; gerekcesiz istek reddedilir.
        bare = await client.post(
            "/api/v1/approval-requests",
            json={"action": "model_version.promote", "model_version_id": version_id},
            headers=researcher_headers,
        )
        assert bare.status_code == 409
        assert bare.json()["code"] == "promote_gate_override_required"

        # Gerekceyle istek kabul edilir; gerekce onaylayana gosterilir.
        justified = await client.post(
            "/api/v1/approval-requests",
            json={
                "action": "model_version.promote",
                "model_version_id": version_id,
                "override_reason": "Beyanlar denetim ekibinden gelecek; pilot kullanim.",
            },
            headers=researcher_headers,
        )
        assert justified.status_code == 201, justified.text
        assert justified.json()["payload"]["override_reason"].startswith("Beyanlar")
        await client.post(
            f"/api/v1/approval-requests/{justified.json()['id']}/cancel",
            headers=researcher_headers,
        )

        # Yayinin kesin engeli (uyum dosyasi eksik) gerekceyle asilamaz.
        publish = await client.post(
            "/api/v1/approval-requests",
            json={
                "action": "model_version.publish",
                "model_version_id": version_id,
                "config": {"repo_id": "test/kosu"},
            },
            headers=researcher_headers,
        )
        assert publish.status_code == 409
        codes = {b["code"] for b in publish.json()["detail"]["blockers"]}
        assert "dossier_incomplete" in codes
    finally:
        await _off(client, admin_headers, seeded)


async def _set_member_role(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any], email: str, role: str
) -> None:
    """Demo projesinde uyenin proje rolu (RBAC)."""
    project_id = seeded["project_id"]
    members = await client.get(f"/api/v1/projects/{project_id}/members", headers=admin_headers)
    member = next(m for m in members.json() if m["email"] == email)
    response = await client.patch(
        f"/api/v1/projects/{project_id}/members/{member['user_id']}",
        json={"role": role},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.text


async def _pending_publish_request(project_id: str, version_id: str) -> str:
    import uuid

    from app.db.session import session_scope
    from app.models.enterprise import ApprovalRequest
    from app.models.identity import User
    from sqlalchemy import select

    async with session_scope() as session:
        requester = (
            await session.execute(select(User).where(User.email == "researcher@example.com"))
        ).scalar_one()
        item = ApprovalRequest(
            project_id=uuid.UUID(project_id),
            action="model_version.publish",
            object_type="model_version",
            object_id=version_id,
            payload_json={"config": {"repo_id": "test/kosu"}},
            status="pending",
            requested_by_id=requester.id,
        )
        session.add(item)
        await session.flush()
        return str(item.id)


async def test_approving_a_hub_publication_needs_the_publish_permission(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """Katkici yayin isteyebilir; onaylayici (yayin yetkisi yok) onaylayamaz, reddedebilir."""
    from .test_rbac import _add, _user

    version_id = await _governed_version(client, admin_headers, seeded)
    project_id = str(seeded["project_id"])
    _, approver_email, approver = await _user(client, admin_headers, ["researcher"])
    assert (
        await _add(client, admin_headers, project_id, approver_email, "approver")
    ).status_code == 201
    try:
        # Gercek yayin istegi yayin token'i ve yayinlanabilir kaynak ister; yetki
        # denetimi yurutmeden ONCE yapildigi icin bekleyen istek dogrudan yazilir.
        request_id = await _pending_publish_request(project_id, version_id)

        refused = await client.post(
            f"/api/v1/approval-requests/{request_id}/approve", json={}, headers=approver
        )
        assert refused.status_code == 403, refused.text
        assert refused.json()["code"] == "permission_denied"
        assert refused.json()["detail"]["permission"] == "export:publish"
        pending = await client.get(
            "/api/v1/approval-requests",
            params={"project_id": project_id, "status": "pending"},
            headers=admin_headers,
        )
        assert request_id in {item["id"] for item in pending.json()}, "istek beklemede kalmali"

        # Reddetmek yayin yetkisi istemez: yayini durdurmak yetkiyi genisletmez.
        rejected = await client.post(
            f"/api/v1/approval-requests/{request_id}/reject",
            json={"note": "Lisans kontrolu bekleniyor."},
            headers=approver,
        )
        assert rejected.status_code == 200, rejected.text
    finally:
        await _off(client, admin_headers, seeded)


async def test_a_promotion_request_is_still_decided_by_an_approver(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """Terfi geri alinabilir (arsiv): onaylayici rolu karar vermeye devam eder."""
    from .test_rbac import _add, _user

    version_id = await _governed_version(client, admin_headers, seeded)
    project_id = str(seeded["project_id"])
    _, approver_email, approver = await _user(client, admin_headers, ["researcher"])
    assert (
        await _add(client, admin_headers, project_id, approver_email, "approver")
    ).status_code == 201
    try:
        await client.post(
            f"/api/v1/model-versions/{version_id}/status",
            json={"status": "validated"},
            headers=researcher_headers,
        )
        created = await client.post(
            "/api/v1/approval-requests",
            json={"action": "model_version.promote", "model_version_id": version_id},
            headers=researcher_headers,
        )
        assert created.status_code == 201, created.text
        decided = await client.post(
            f"/api/v1/approval-requests/{created.json()['id']}/approve", json={}, headers=approver
        )
        assert decided.status_code == 200, decided.text
        assert decided.json()["request"]["status"] == "executed"
    finally:
        await _off(client, admin_headers, seeded)
