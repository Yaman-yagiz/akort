"""Kimlik saglayicisina ulasilamayinca SSO 500 degil, acik bir hata verir.

Canli (Arch, 2026-12-15): ag kopunca Kaggle aktarimi yakalanmamis
`httpx.ConnectError` ile 500 dondurdu; OIDC kesfi ve kod degisimi ayni
kaliptaydi.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from app.core.errors import AuthenticationError

ISSUER = "https://idp.test"


def _fake_idp(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    from app.core.config import settings
    from app.services import oidc

    monkeypatch.setattr(settings, "oidc_issuer", ISSUER)
    oidc._discovery_cache.clear()
    real_client = httpx.AsyncClient

    def client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)


def _down(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("Temporary failure in name resolution", request=request)


def _not_json(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text="<html>proxy login</html>")


@pytest.mark.parametrize("handler", [_down, _not_json], ids=["unreachable", "not-json"])
async def test_discovery_failure_is_an_auth_error(
    monkeypatch: pytest.MonkeyPatch, handler: Any
) -> None:
    from app.services import oidc

    _fake_idp(monkeypatch, handler)
    with pytest.raises(AuthenticationError) as info:
        await oidc.discovery()
    assert info.value.code == "oidc_discovery_failed"


@pytest.mark.parametrize("handler", [_down, _not_json], ids=["unreachable", "not-json"])
async def test_code_exchange_failure_is_an_auth_error(
    monkeypatch: pytest.MonkeyPatch, handler: Any
) -> None:
    from app.services import oidc

    _fake_idp(monkeypatch, handler)

    async def discovery() -> dict[str, Any]:
        return {"issuer": ISSUER, "token_endpoint": f"{ISSUER}/token"}

    monkeypatch.setattr(oidc, "discovery", discovery)
    with pytest.raises(AuthenticationError) as info:
        await oidc._exchange_code("kod", "dogrulayici")
    assert info.value.code == "oidc_exchange_failed"


async def test_a_reachable_idp_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import oidc

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/openid-configuration"):
            return httpx.Response(200, json={"issuer": ISSUER, "token_endpoint": f"{ISSUER}/t"})
        return httpx.Response(200, json={"id_token": "x"})

    _fake_idp(monkeypatch, handler)
    assert (await oidc.discovery())["issuer"] == ISSUER
    assert await oidc._exchange_code("kod", "dogrulayici") == {"id_token": "x"}
