"""Settings > Credentials > Test: testing a stored token against its service.

External services (Hugging Face whoami, gated repo HEAD, Kaggle) are faked here;
live testing with real tokens was done separately. The core contract: the token
value never reaches the response, the audit log or the logs; testing writes nothing.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from app.services import credential_checks, credentials

from .conftest import requires_docker

DOWNLOAD = "hf_" + "d" * 34
PUBLISH = "hf_" + "p" * 34
KAGGLE = "KGAT_" + "k" * 24


def _payload(role: str, **extra: Any) -> dict[str, Any]:
    token: dict[str, Any] = {"role": role, "displayName": "Akort"}
    if "fine" in extra:
        token["fineGrained"] = extra.pop("fine")
    return {"name": "example-user", "orgs": extra.pop("orgs", []), "auth": {"accessToken": token}}


@pytest.fixture
def tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    async def download() -> str:
        return DOWNLOAD

    async def publish() -> str:
        return PUBLISH

    async def kaggle() -> str:
        return KAGGLE

    monkeypatch.setattr(credentials, "get_hf_token", download)
    monkeypatch.setattr(credentials, "get_hf_publish_token", publish)
    monkeypatch.setattr(credentials, "get_kaggle_token", kaggle)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fake Hub: token -> whoami response; repo -> access."""
    state: dict[str, Any] = {"whoami": {}, "access": {}, "error": None}

    def whoami(token: str) -> tuple[dict[str, Any] | None, str | None]:
        if state["error"]:
            return None, state["error"]
        return state["whoami"][token], None

    def probe(repo: str, token: str) -> bool | None:
        return state["access"].get(repo)

    monkeypatch.setattr(credential_checks, "_whoami", whoami)
    monkeypatch.setattr("app.services.hf_import._probe_access", probe)
    return state


# --- Decision logic (no database needed) -----------------------------------


def test_publish_namespaces_follow_the_token_type() -> None:
    classic = _payload(
        "write",
        orgs=[
            {"name": "ofis", "roleInOrg": "write"},
            {"name": "okuma-org", "roleInOrg": "read"},
        ],
    )
    assert credential_checks.publish_namespaces(classic) == ["example-user", "ofis"]
    fine = _payload(
        "fineGrained",
        fine={
            "scoped": [
                {"entity": {"name": "example-user"}, "permissions": ["repo.write"]},
                {"entity": {"name": "ofis"}, "permissions": ["repo.content.read"]},
            ]
        },
    )
    assert credential_checks.publish_namespaces(fine) == ["example-user"]
    assert credential_checks.publish_namespaces(_payload("read")) == []


def test_every_produced_code_is_declared() -> None:
    with pytest.raises(AssertionError):
        credential_checks._check("hf_authenticated", "ok", gizli="x")
    with pytest.raises(KeyError):
        credential_checks._check("uydurma", "ok")


@pytest.mark.integration
@requires_docker
async def test_a_read_download_token_reports_gated_access(
    seeded: dict[str, Any], tokens: None, hub: dict[str, Any], session: Any
) -> None:
    hub["whoami"][DOWNLOAD] = _payload(
        "fineGrained",
        fine={
            "scoped": [{"entity": {"name": "example-user"}, "permissions": ["repo.content.read"]}]
        },
    )
    # Seed catalog: Llama 3.2 is gated.
    hub["access"] = {"meta-llama/Llama-3.2-1B-Instruct": False}
    result = await credential_checks.check_credential(session, "hf_token")
    assert result is not None and result.ok
    assert result.account == "example-user" and result.scope == "read"
    codes = {check.code: check for check in result.checks}
    assert codes["hf_download_read_only"].status == "ok"
    denied = [c for c in result.checks if c.code == "hf_gated_denied"]
    assert {c.detail["repo"] for c in denied} >= {"meta-llama/Llama-3.2-1B-Instruct"}
    assert all(c.status == "warn" for c in denied)  # the token works; no access to that repo
    assert "hf_extra_permissions" not in codes


@pytest.mark.integration
@requires_docker
async def test_a_write_download_token_and_broad_publish_token_are_warned(
    seeded: dict[str, Any], tokens: None, hub: dict[str, Any], session: Any
) -> None:
    hub["whoami"][DOWNLOAD] = _payload("write")
    hub["whoami"][PUBLISH] = _payload(
        "fineGrained",
        fine={
            "global": ["post.write"],
            "scoped": [
                {
                    "entity": {"name": "example-user"},
                    "permissions": ["repo.write", "inference.endpoints.write"],
                }
            ],
        },
    )
    download = await credential_checks.check_credential(session, "hf_token")
    assert download is not None
    codes = {check.code for check in download.checks}
    assert {"hf_download_can_write", "hf_classic_write"} <= codes

    publish = await credential_checks.check_credential(session, "hf_publish_token")
    assert publish is not None and publish.ok
    by_code = {check.code: check for check in publish.checks}
    assert by_code["hf_publish_can_write"].status == "ok"
    assert by_code["hf_publish_namespaces"].detail == {"namespaces": "example-user"}
    assert by_code["hf_extra_permissions"].detail == {
        "permissions": "inference.endpoints.write, post.write"
    }
    # The publish token does not test the gated repo list (that is the download token's job).
    assert not any(code.startswith("hf_gated") for code in by_code)


@pytest.mark.integration
@requires_docker
async def test_a_read_publish_token_fails_and_an_invalid_token_is_named(
    seeded: dict[str, Any], tokens: None, hub: dict[str, Any], session: Any
) -> None:
    hub["whoami"][PUBLISH] = _payload("read")
    publish = await credential_checks.check_credential(session, "hf_publish_token")
    assert publish is not None and not publish.ok
    assert any(c.code == "hf_publish_read_only" and c.status == "fail" for c in publish.checks)

    hub["error"] = "invalid"
    invalid = await credential_checks.check_credential(session, "hf_token")
    assert invalid is not None and not invalid.ok
    assert [c.code for c in invalid.checks] == ["hf_invalid"]

    hub["error"] = "unreachable"
    offline = await credential_checks.check_credential(session, "hf_token")
    assert offline is not None and [c.status for c in offline.checks] == ["unknown"]


@pytest.mark.parametrize(
    ("status", "code", "ok"),
    [
        (200, "kaggle_authenticated", True),
        (403, "kaggle_authenticated", True),  # identity correct, competition rules not accepted
        (401, "kaggle_invalid", False),
        (503, "kaggle_unreachable", False),
    ],
)
async def test_the_kaggle_token_is_checked_against_an_authenticated_endpoint(
    monkeypatch: pytest.MonkeyPatch, tokens: None, status: int, code: str, ok: bool
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json={})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        credential_checks.httpx,
        "AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs),
    )
    result = await credential_checks.check_credential(None, "kaggle_token")  # type: ignore[arg-type]
    assert result is not None and result.ok is ok
    assert [c.code for c in result.checks] == [code]
    assert seen[0].headers["authorization"] == f"Bearer {KAGGLE}"


# --- API ------------------------------------------------------------------------


@pytest.mark.integration
@requires_docker
async def test_the_endpoint_is_admin_only_never_echoes_and_is_audited(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    tokens: None,
    hub: dict[str, Any],
) -> None:
    hub["whoami"][PUBLISH] = _payload(
        "fineGrained",
        fine={"scoped": [{"entity": {"name": "example-user"}, "permissions": ["repo.write"]}]},
    )
    path = "/api/v1/credentials/hf_publish_token/test"
    assert (await client.post(path, headers=researcher_headers)).status_code == 403

    response = await client.post(path, headers=admin_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is True and body["scope"] == "write"
    assert PUBLISH not in response.text

    audit = await client.get(
        "/api/v1/audit-logs", params={"action": "credential.test"}, headers=admin_headers
    )
    entry = next(row for row in audit.json()["items"] if row["object_id"] == "hf_publish_token")
    assert entry["detail"]["ok"] is True
    assert "hf_publish_can_write" in entry["detail"]["codes"]
    assert PUBLISH not in str(entry)

    unknown = await client.post("/api/v1/credentials/uydurma/test", headers=admin_headers)
    assert unknown.status_code == 404


@pytest.mark.integration
@requires_docker
async def test_an_unconfigured_token_cannot_be_tested(
    client: Any, admin_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def nothing() -> None:
        return None

    monkeypatch.setattr(credentials, "get_kaggle_token", nothing)
    response = await client.post("/api/v1/credentials/kaggle_token/test", headers=admin_headers)
    assert response.status_code == 409
    assert response.json()["code"] == "credential_not_configured"
