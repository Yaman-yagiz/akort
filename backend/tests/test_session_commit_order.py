"""Istek oturumu yanit gonderilmeden commit edilir.

FastAPI 0.118+ yield'li bagimliligin kapanisini (bizde `get_db`'nin commit'i)
varsayilan olarak yanit GONDERILDIKTEN sonra calistirir. Canlida: veri seti
olusturma 201 donuyor, istemci hemen yeni versiyona dosya yuklediginde kayit
henuz commit edilmemis oldugu icin 404 aliyordu. ASGI test istemcisi
uygulamanin bitmesini bekledigi icin yaris birim testlerinde gorunmuyordu;
bu test sirayi dogrudan olcer.
"""

from __future__ import annotations

from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def test_the_commit_happens_before_the_response_starts(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from app.main import create_app
    from asgi_lifespan import LifespanManager
    from sqlalchemy.ext.asyncio import AsyncSession

    events: list[str] = []
    original_commit = AsyncSession.commit

    async def recording_commit(self: AsyncSession) -> None:
        await original_commit(self)
        events.append("commit")

    monkeypatch.setattr(AsyncSession, "commit", recording_commit)
    app = create_app()

    async def spy(scope: Any, receive: Any, send: Any) -> None:
        async def spy_send(message: Any) -> None:
            if message["type"] == "http.response.start":
                events.append("response")
            await send(message)

        await app(scope, receive, spy_send)

    async with LifespanManager(app, startup_timeout=60):
        transport = httpx.ASGITransport(app=spy)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            events.clear()
            # Giris yenileme belirtecini ve son giris zamanini yazar (commit).
            response = await client.post(
                "/api/v1/auth/login",
                json={"email": "researcher@example.com", "password": "researcher12345"},
            )
    assert response.status_code == 200, response.text
    assert "commit" in events and "response" in events, events
    assert events.index("commit") < events.index("response"), events


def test_the_request_session_is_function_scoped() -> None:
    from app.api.deps import DbSession

    dependency = DbSession.__metadata__[0]
    assert dependency.scope == "function"
