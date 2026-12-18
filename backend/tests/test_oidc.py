"""Enterprise SSO: signature, nonce, single-use state and handoff code."""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

ISSUER = "https://idp.test"
CLIENT_ID = "akort"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class _SigningKey:
    def __init__(self, key: Any) -> None:
        self.key = key


class _FakeJwks:
    def __init__(self, _uri: str) -> None:
        pass

    def get_signing_key_from_jwt(self, _token: str) -> _SigningKey:
        return _SigningKey(KEY.public_key())


def _id_token(claims: dict[str, Any], *, key: Any = KEY) -> str:
    now = int(time.time())
    body = {"iss": ISSUER, "aud": CLIENT_ID, "iat": now, "exp": now + 300, **claims}
    return jwt.encode(body, key, algorithm="RS256")


@pytest.fixture
def idp(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Discovery and code exchange go to a fake IdP; signature verification is REAL."""
    from app.core.config import settings
    from app.services import oidc

    monkeypatch.setattr(settings, "oidc_issuer", ISSUER)
    monkeypatch.setattr(settings, "oidc_client_id", CLIENT_ID)
    monkeypatch.setattr(settings, "oidc_frontend_url", "http://ui.test/login")
    monkeypatch.setattr(settings, "oidc_role_claim", "groups")
    monkeypatch.setattr(settings, "oidc_role_map", '{"ml-researchers": "researcher"}')
    state: dict[str, Any] = {"claims": {}, "key": KEY}

    async def discovery() -> dict[str, Any]:
        return {
            "issuer": ISSUER,
            "authorization_endpoint": f"{ISSUER}/authorize",
            "token_endpoint": f"{ISSUER}/token",
            "jwks_uri": f"{ISSUER}/jwks",
        }

    async def exchange(code: str, verifier: str) -> dict[str, Any]:
        assert verifier, "PKCE dogrulayicisi gonderilmedi"
        return {"id_token": _id_token(state["claims"], key=state["key"])}

    monkeypatch.setattr(oidc, "discovery", discovery)
    monkeypatch.setattr(oidc, "_exchange_code", exchange)
    monkeypatch.setattr(oidc.jwt, "PyJWKClient", _FakeJwks)
    return state


async def _start(client: Any) -> dict[str, str]:
    response = await client.get("/api/v1/auth/oidc/login", follow_redirects=False)
    assert response.status_code == 302
    query = parse_qs(urlparse(response.headers["location"]).query)
    assert query["code_challenge_method"] == ["S256"]
    return {"state": query["state"][0], "nonce": query["nonce"][0]}


async def _callback(client: Any, state: str) -> dict[str, list[str]]:
    response = await client.get(
        "/api/v1/auth/oidc/callback", params={"code": "kod", "state": state}, follow_redirects=False
    )
    assert response.status_code == 302
    return parse_qs(urlparse(response.headers["location"]).query)


async def test_a_full_sso_login_issues_platform_tokens_without_putting_them_in_the_url(
    client: Any, idp: dict[str, Any], seeded: dict[str, Any]
) -> None:
    start = await _start(client)
    idp["claims"] = {
        "sub": "u-100",
        "email": "ayse@sirket.com.tr",
        "email_verified": True,
        "name": "Ayse",
        "nonce": start["nonce"],
        "groups": ["ml-researchers"],
    }
    query = await _callback(client, start["state"])
    assert "sso" in query, query
    # Tokens are NOT in the URL; only a single-use handoff code.
    assert "access_token" not in str(query)

    exchanged = await client.post("/api/v1/auth/oidc/exchange", json={"code": query["sso"][0]})
    assert exchanged.status_code == 200, exchanged.text
    body = exchanged.json()
    assert body["user"]["email"] == "ayse@sirket.com.tr"
    assert "researcher" in body["user"]["roles"]
    me = await client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"}
    )
    assert me.status_code == 200

    # The handoff code is SINGLE USE.
    replay = await client.post("/api/v1/auth/oidc/exchange", json={"code": query["sso"][0]})
    assert replay.status_code == 401


async def test_the_state_cannot_be_replayed(
    client: Any, idp: dict[str, Any], seeded: dict[str, Any]
) -> None:
    start = await _start(client)
    idp["claims"] = {"sub": "u-101", "email": "ali@sirket.com.tr", "nonce": start["nonce"]}
    first = await _callback(client, start["state"])
    assert "sso" in first
    second = await _callback(client, start["state"])
    assert second["sso_error"] == ["oidc_state_invalid"]


async def test_a_token_signed_by_another_key_is_refused(
    client: Any, idp: dict[str, Any], seeded: dict[str, Any]
) -> None:
    start = await _start(client)
    idp["claims"] = {"sub": "u-102", "email": "sahte@sirket.com.tr", "nonce": start["nonce"]}
    idp["key"] = OTHER_KEY
    query = await _callback(client, start["state"])
    assert query["sso_error"] == ["oidc_token_invalid"]


async def test_a_token_from_another_login_attempt_is_refused(
    client: Any, idp: dict[str, Any], seeded: dict[str, Any]
) -> None:
    """If the nonce belongs to another request, the ID token was replayed."""
    start = await _start(client)
    idp["claims"] = {"sub": "u-103", "email": "x@sirket.com.tr", "nonce": "baska-bir-istek"}
    query = await _callback(client, start["state"])
    assert query["sso_error"] == ["oidc_nonce_mismatch"]


async def test_sso_does_not_silently_take_over_a_local_account(
    client: Any, idp: dict[str, Any], seeded: dict[str, Any]
) -> None:
    """Someone who can change their e-mail at the IdP could take over the local admin account."""
    from app.core.config import settings

    start = await _start(client)
    idp["claims"] = {"sub": "u-104", "email": settings.seed_admin_email, "nonce": start["nonce"]}
    query = await _callback(client, start["state"])
    assert query["sso_error"] == ["oidc_local_account_exists"]


async def test_an_sso_user_cannot_bypass_sso_with_a_local_password(
    client: Any, idp: dict[str, Any], seeded: dict[str, Any]
) -> None:
    """When the organization disables the user at the IdP, access must end too."""
    start = await _start(client)
    idp["claims"] = {"sub": "u-105", "email": "veli@sirket.com.tr", "nonce": start["nonce"]}
    await _callback(client, start["state"])
    response = await client.post(
        "/api/v1/auth/login",
        json={"email": "veli@sirket.com.tr", "password": "herhangi-bir-parola"},
    )
    assert response.status_code == 401


async def test_leaving_the_idp_group_removes_the_role_at_next_login(
    client: Any, idp: dict[str, Any], seeded: dict[str, Any]
) -> None:
    start = await _start(client)
    idp["claims"] = {
        "sub": "u-106",
        "email": "zeynep@sirket.com.tr",
        "nonce": start["nonce"],
        "groups": ["ml-researchers"],
    }
    first = await _callback(client, start["state"])
    user = (await client.post("/api/v1/auth/oidc/exchange", json={"code": first["sso"][0]})).json()[
        "user"
    ]
    assert "researcher" in user["roles"]

    start = await _start(client)
    idp["claims"] = {
        "sub": "u-106",
        "email": "zeynep@sirket.com.tr",
        "nonce": start["nonce"],
        "groups": ["baska"],
    }
    second = await _callback(client, start["state"])
    again = (
        await client.post("/api/v1/auth/oidc/exchange", json={"code": second["sso"][0]})
    ).json()["user"]
    # A person REMOVED from the mapped group loses the role and falls back to the
    # default role. Previously, when the mapping came back empty, existing roles were KEPT.
    assert "researcher" not in again["roles"]
    assert again["roles"] == ["viewer"]


async def test_the_config_endpoint_leaks_no_secret(
    client: Any, idp: dict[str, Any], seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import settings
    from pydantic import SecretStr

    monkeypatch.setattr(settings, "oidc_client_secret", SecretStr("cok-gizli-istemci-sirri"))
    body = (await client.get("/api/v1/auth/oidc/config")).text
    assert "cok-gizli" not in body
    assert '"enabled":true' in body.replace(" ", "")


async def test_an_email_outside_the_allowed_domains_is_refused(
    client: Any, idp: dict[str, Any], seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import settings

    monkeypatch.setattr(settings, "oidc_allowed_domains", "sirket.com.tr")
    start = await _start(client)
    idp["claims"] = {"sub": "u-107", "email": "disari@baska.com", "nonce": start["nonce"]}
    query = await _callback(client, start["state"])
    assert "sso" not in query
    assert query["sso_error"] == ["oidc_domain_not_allowed"]


async def test_an_unverified_email_is_refused(
    client: Any, idp: dict[str, Any], seeded: dict[str, Any]
) -> None:
    """An unverified e-mail is a way to open an account with someone else's address."""
    start = await _start(client)
    idp["claims"] = {
        "sub": "u-108",
        "email": "dogrulanmamis@sirket.com.tr",
        "email_verified": False,
        "nonce": start["nonce"],
    }
    query = await _callback(client, start["state"])
    assert "sso" not in query
    assert query["sso_error"] == ["oidc_email_unverified"]
