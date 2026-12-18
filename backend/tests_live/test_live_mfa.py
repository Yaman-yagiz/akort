"""Live: two-step verification (TOTP) against the running API.

Codes come from an INDEPENDENT RFC 6238 implementation in this file (the platform's
`app/core/totp.py` is not used): this is how working with a real authenticator
app is tested.

Creates its own QA users and DELETES them at the end; does not touch the demo accounts.
The role requirement (`MFA_REQUIRED_ROLES`) cannot be tried without changing the live
install; `tests/test_mfa.py` covers it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import struct
import time
import uuid
from collections.abc import Iterator
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from tests_live.conftest import API_URL, Api

PASSWORD = "canli-mfa-parola-1"  # noqa: S105 - test password of the QA user


def _code(secret: str, step: int) -> str:
    key = base64.b32decode(secret + "=" * (-len(secret) % 8))
    mac = hmac.new(key, struct.pack(">Q", step), hashlib.sha1).digest()
    offset = mac[-1] & 0x0F
    return f"{(struct.unpack('>I', mac[offset : offset + 4])[0] & 0x7FFFFFFF) % 1_000_000:06d}"


def fresh_code(secret: str, used: int | None) -> tuple[str, int]:
    """The code of a step not used yet (the current or the next step).

    The platform does not accept the same step twice; if needed, it waits for the
    next 30 s window (in a real app the user waits too).
    """
    while True:
        now = time.time()
        current = int(now // 30)
        for step in (current, current + 1):
            if used is None or step > used:
                return _code(secret, step), step
        time.sleep(30 - now % 30 + 0.5)


class Account:
    def __init__(self, email: str, user_id: str) -> None:
        self.email = email
        self.id = user_id
        self.secret = ""
        self.used: int | None = None
        self.recovery: list[str] = []
        self.client = httpx.Client(base_url=API_URL, timeout=60)

    def login(self) -> dict[str, Any]:
        response = self.client.post(
            "/v1/auth/login", json={"email": self.email, "password": PASSWORD}
        )
        assert response.status_code == 200, response.text
        return dict(response.json())

    def headers(self, body: dict[str, Any]) -> dict[str, str]:
        return {"Authorization": f"Bearer {body['access_token']}"}

    def code(self) -> str:
        value, self.used = fresh_code(self.secret, self.used)
        return value


@pytest.fixture(scope="module")
def accounts(admin: Api) -> Iterator[list[Account]]:
    created: list[Account] = []
    yield created
    for account in created:
        admin.delete(f"/v1/users/{account.id}", json={"confirm_name": account.email})


def _account(admin: Api, accounts: list[Account]) -> Account:
    email = f"qa-mfa-{uuid.uuid4().hex[:8]}@example.com"
    user = admin.ok(
        admin.post(
            "/v1/users",
            json={
                "email": email,
                "password": PASSWORD,
                "display_name": "QA MFA",
                "roles": ["researcher"],
            },
        ),
        201,
    )
    account = Account(email, user["id"])
    accounts.append(account)
    return account


def _enable(account: Account) -> dict[str, Any]:
    tokens = account.login()
    setup = account.client.post(
        "/v1/auth/mfa/setup", json={"password": PASSWORD}, headers=account.headers(tokens)
    )
    assert setup.status_code == 200, setup.text
    body = setup.json()
    account.secret = body["secret"]
    uri = urlparse(body["otpauth_uri"])
    query = parse_qs(uri.query)
    # The QR content the app reads: defaults (SHA1, 6 digits, 30 s).
    assert uri.scheme == "otpauth" and uri.netloc == "totp"
    assert query["secret"] == [account.secret] and query["digits"] == ["6"]
    assert query["period"] == ["30"] and query["algorithm"] == ["SHA1"]
    enabled = account.client.post(
        "/v1/auth/mfa/enable", json={"code": account.code()}, headers=account.headers(tokens)
    )
    assert enabled.status_code == 200, enabled.text
    result = dict(enabled.json())
    account.recovery = result["recovery_codes"]
    # The old session opened without MFA was closed.
    stale = account.client.get("/v1/auth/me", headers=account.headers(tokens))
    assert stale.status_code == 401
    return result


def _challenge(account: Account) -> str:
    body = account.login()
    assert body.get("mfa_required") is True and body["purpose"] == "verify", body
    assert "access_token" not in body
    return str(body["mfa_token"])


def _verify(account: Account, code: str) -> httpx.Response:
    return account.client.post(
        "/v1/auth/mfa/verify", json={"mfa_token": _challenge(account), "code": code}
    )


def test_a_password_alone_no_longer_opens_a_session(admin: Api, accounts: list[Account]) -> None:
    account = _account(admin, accounts)
    enabled = _enable(account)
    assert len(account.recovery) == 10
    assert enabled["user"]["mfa_enabled"] is True

    mfa_token = _challenge(account)
    assert (
        account.client.get(
            "/v1/auth/me", headers={"Authorization": f"Bearer {mfa_token}"}
        ).status_code
        == 401
    )
    wrong = account.client.post(
        "/v1/auth/mfa/verify", json={"mfa_token": mfa_token, "code": "000000"}
    )
    assert wrong.status_code == 422 and wrong.json()["code"] == "mfa_code_invalid"
    code = account.code()
    ok = account.client.post("/v1/auth/mfa/verify", json={"mfa_token": mfa_token, "code": code})
    assert ok.status_code == 200, ok.text
    assert account.client.get("/v1/auth/me", headers=account.headers(ok.json())).status_code == 200
    # The same code does not pass twice.
    assert _verify(account, code).status_code == 422

    logins = admin.ok(
        admin.get("/v1/audit-logs", params={"action": "auth.login", "search": account.email})
    )["items"]
    assert any(row["detail"].get("method") == "password+totp" for row in logins)

    # A recovery code works once.
    first = _verify(account, account.recovery[0])
    assert first.status_code == 200, first.text
    assert _verify(account, account.recovery[0]).status_code == 422
    status = account.client.get("/v1/auth/mfa", headers=account.headers(first.json())).json()
    assert status["enabled"] is True and status["recovery_codes_remaining"] == 9

    # The secret and the codes appear in no response.
    for path in ("/v1/auth/mfa", "/v1/auth/me"):
        text = account.client.get(path, headers=account.headers(first.json())).text
        assert account.secret not in text and account.recovery[1] not in text
    users = admin.get("/v1/users", params={"limit": 200}).text
    assert account.secret not in users

    # Turning it off: password and code.
    headers = account.headers(first.json())
    refused = account.client.post(
        "/v1/auth/mfa/disable",
        json={"password": "yanlis-parola-9", "code": account.code()},
        headers=headers,
    )
    assert refused.status_code == 422
    disabled = account.client.post(
        "/v1/auth/mfa/disable", json={"password": PASSWORD, "code": account.code()}, headers=headers
    )
    assert disabled.status_code == 200, disabled.text
    assert "access_token" in account.login()


def test_wrong_codes_lock_the_second_step(admin: Api, accounts: list[Account]) -> None:
    account = _account(admin, accounts)
    _enable(account)
    mfa_token = _challenge(account)
    statuses = [
        account.client.post(
            "/v1/auth/mfa/verify", json={"mfa_token": mfa_token, "code": "123456"}
        ).status_code
        for _ in range(5)
    ]
    assert statuses == [422, 422, 422, 422, 429], statuses
    locked = account.client.post(
        "/v1/auth/mfa/verify", json={"mfa_token": mfa_token, "code": account.code()}
    )
    assert locked.status_code == 429 and locked.json()["code"] == "mfa_locked"
    assert int(locked.headers["retry-after"]) > 0
    audit = admin.ok(
        admin.get("/v1/audit-logs", params={"action": "auth.mfa_locked", "search": account.email})
    )["items"]
    assert audit, "the lockout was not written to the audit log"


def test_an_admin_resets_a_lost_device(admin: Api, accounts: list[Account]) -> None:
    account = _account(admin, accounts)
    _enable(account)
    signed_in = account.client.post(
        "/v1/auth/mfa/verify", json={"mfa_token": _challenge(account), "code": account.code()}
    )
    assert signed_in.status_code == 200
    mismatch = admin.post(
        f"/v1/users/{account.id}/mfa/reset", json={"confirm_name": "baska@example.com"}
    )
    assert mismatch.status_code == 422
    reset = admin.post(f"/v1/users/{account.id}/mfa/reset", json={"confirm_name": account.email})
    assert reset.status_code == 200 and reset.json()["mfa_enabled"] is False
    # The user's session was closed; they now sign in with a single step.
    assert (
        account.client.get("/v1/auth/me", headers=account.headers(signed_in.json())).status_code
        == 401
    )
    assert "access_token" in account.login()
    audit = admin.ok(admin.get("/v1/audit-logs", params={"action": "user.mfa_reset"}))["items"]
    assert any(row["detail"].get("target_email") == account.email for row in audit)


def test_an_api_token_cannot_manage_mfa(researcher: Api) -> None:
    created = researcher.ok(
        researcher.post(
            "/v1/api-tokens", json={"name": "qa-mfa", "scopes": ["read"], "lifetime_days": 1}
        )
    )
    try:
        with httpx.Client(base_url=API_URL, timeout=30) as client:
            response = client.get(
                "/v1/auth/mfa", headers={"Authorization": f"Bearer {created['token']}"}
            )
        assert response.status_code == 403
        assert response.json()["code"] == "api_token_not_allowed"
    finally:
        researcher.post(
            f"/v1/api-tokens/{created['id']}/revoke", json={"confirm_name": created["name"]}
        )
