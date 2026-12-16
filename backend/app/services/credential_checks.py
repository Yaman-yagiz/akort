"""Kayitli token'i gercek servise karsi sinama (Ayarlar > Kimlik bilgileri > Sina).

Token sunucudan CIKMAZ: istek API surecinden yapilir, yanita yalnizca sonuc
(hesap adi, yetki, erisim durumu) girer. Hicbir sey yazilmaz: Hub'da depo
olusturulmaz, yayin yapilmaz, agirlik indirilmez (kapali depolar icin yalnizca
`config.json` HEAD istegi).

Her sonuc bir KOD + durum + ayrinti ucludur; metni arayuz kendi dilinde
kurar (`credentialCheck.<kod>`). Kodlar ve ayrinti alanlari `CHECKS`
sozlugunde tek yerde durur; `test_server_text_contract` her kodun iki dilde
metni oldugunu ve yer tutucularin ayrintidan doldugunu denetler.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.db.base import utcnow
from app.services import credentials

log = get_logger(__name__)

CheckStatus = Literal["ok", "warn", "fail", "unknown"]

# kod -> ayrintida gonderilen alanlar (arayuz metninin yer tutuculari).
CHECKS: dict[str, set[str]] = {
    "hf_authenticated": {"account", "token_name"},
    "hf_invalid": set(),
    "hf_unreachable": set(),
    "hf_download_read_only": set(),
    "hf_download_can_write": set(),
    "hf_gated_granted": {"repo"},
    "hf_gated_denied": {"repo"},
    "hf_gated_unknown": {"repo"},
    "hf_no_gated_models": set(),
    "hf_publish_can_write": set(),
    "hf_publish_read_only": set(),
    "hf_publish_namespaces": {"namespaces"},
    "hf_publish_no_namespace": set(),
    "hf_extra_permissions": {"permissions"},
    "hf_classic_write": set(),
    "kaggle_authenticated": set(),
    "kaggle_invalid": set(),
    "kaggle_unreachable": set(),
}

# Kapali depo sinamasinda en fazla bu kadar katalog modeli sorulur.
MAX_GATED_PROBES = 20
# Yayin icin yeterli ayrintili (fine-grained) izinler; otesi "gereginden genis".
_PUBLISH_PERMISSIONS = {"repo.content.read", "repo.access.read", "repo.write", "collection.read"}
_DOWNLOAD_PERMISSIONS = {"repo.content.read", "repo.access.read", "collection.read"}
# Klasik `write` token'inda yayin yapilabilecek organizasyon rolleri.
_WRITE_ROLES = {"admin", "write", "contributor"}
# Kimlik isteyen, salt okunur bir Kaggle ucu. Veri seti listesi gecersiz
# token'la da 200 doner; yarisma dosya listesi token'siz ve gecersiz token'la
# 401, gecerli token'la 200 (kurallar kabul edilmemisse 403) doner.
_KAGGLE_AUTH_PROBE = "https://www.kaggle.com/api/v1/competitions/data/list/titanic"


@dataclass
class Check:
    code: str
    status: CheckStatus
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "status": self.status, "detail": self.detail}


def _check(code: str, status: CheckStatus, **detail: Any) -> Check:
    expected = CHECKS[code]
    assert set(detail) <= expected, f"{code}: tanimsiz ayrinti {set(detail) - expected}"
    return Check(code, status, detail)


@dataclass
class CredentialTest:
    name: str
    ok: bool
    checked_at: datetime
    account: str | None = None
    token_name: str | None = None
    scope: Literal["read", "write"] | None = None
    checks: list[Check] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "checked_at": self.checked_at,
            "account": self.account,
            "token_name": self.token_name,
            "scope": self.scope,
            "checks": [check.to_dict() for check in self.checks],
        }


# --- Hugging Face -----------------------------------------------------------


def _whoami(token: str) -> tuple[dict[str, Any] | None, str | None]:
    """(yanit, hata) - hata: `invalid` (401) ya da `unreachable`."""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    try:
        return dict(HfApi().whoami(token=token)), None
    except HfHubHTTPError as exc:
        status = getattr(exc.response, "status_code", None)
        return None, "invalid" if status in {401, 403} else "unreachable"
    except Exception:  # ag hatasi
        return None, "unreachable"


def _access_token(payload: dict[str, Any]) -> dict[str, Any]:
    return dict((payload.get("auth") or {}).get("accessToken") or {})


def _fine_grained_permissions(payload: dict[str, Any]) -> set[str]:
    fine = _access_token(payload).get("fineGrained") or {}
    found = set(fine.get("global") or [])
    for entry in fine.get("scoped") or []:
        found.update(entry.get("permissions") or [])
    return found


def publish_namespaces(payload: dict[str, Any]) -> list[str]:
    """Bu token'la depo olusturulup yazilabilecek alanlar (kullanici, organizasyon)."""
    token = _access_token(payload)
    role = token.get("role")
    if role == "write":
        names = [str(payload.get("name"))] if payload.get("name") else []
        names += [
            str(org.get("name"))
            for org in payload.get("orgs") or []
            if org.get("name") and org.get("roleInOrg") in _WRITE_ROLES
        ]
        return names
    if role == "fineGrained":
        fine = token.get("fineGrained") or {}
        return [
            str((entry.get("entity") or {}).get("name"))
            for entry in fine.get("scoped") or []
            if "repo.write" in (entry.get("permissions") or [])
            and (entry.get("entity") or {}).get("name")
        ]
    return []


def _authenticated(payload: dict[str, Any]) -> Check:
    return _check(
        "hf_authenticated",
        "ok",
        account=payload.get("name"),
        token_name=_access_token(payload).get("displayName"),
    )


async def _gated_checks(session: AsyncSession, token: str) -> list[Check]:
    from app.models.model import BaseModelCatalog
    from app.services.hf_import import _probe_access

    rows = (
        (
            await session.execute(
                select(BaseModelCatalog.hf_id)
                .where(
                    BaseModelCatalog.requires_hf_token.is_(True),
                    BaseModelCatalog.hf_id.is_not(None),
                )
                .order_by(BaseModelCatalog.hf_id)
                .limit(MAX_GATED_PROBES)
            )
        )
        .scalars()
        .all()
    )
    repos = [repo for repo in rows if repo]
    if not repos:
        return [_check("hf_no_gated_models", "ok")]
    results = await asyncio.gather(
        *(asyncio.to_thread(_probe_access, repo, token) for repo in repos)
    )
    checks = []
    for repo, allowed in zip(repos, results, strict=True):
        if allowed is True:
            checks.append(_check("hf_gated_granted", "ok", repo=repo))
        elif allowed is False:
            checks.append(_check("hf_gated_denied", "warn", repo=repo))
        else:
            checks.append(_check("hf_gated_unknown", "unknown", repo=repo))
    return checks


async def _test_hf(session: AsyncSession, name: str, token: str) -> CredentialTest:
    result = CredentialTest(name=name, ok=False, checked_at=utcnow())
    payload, error = await asyncio.to_thread(_whoami, token)
    if payload is None:
        code = "hf_invalid" if error == "invalid" else "hf_unreachable"
        result.checks.append(_check(code, "fail" if error == "invalid" else "unknown"))
        return result

    scope = credentials.scope_from_whoami(payload)
    credentials.remember_token_scope(token, scope)
    result.account = payload.get("name")
    result.token_name = _access_token(payload).get("displayName")
    result.scope = scope
    result.checks.append(_authenticated(payload))
    role = _access_token(payload).get("role")
    permissions = _fine_grained_permissions(payload)

    if name == credentials.HF_PUBLISH_TOKEN_SECRET:
        if scope == "write":
            result.checks.append(_check("hf_publish_can_write", "ok"))
            namespaces = publish_namespaces(payload)
            if namespaces:
                result.checks.append(
                    _check("hf_publish_namespaces", "ok", namespaces=", ".join(namespaces))
                )
            else:
                result.checks.append(_check("hf_publish_no_namespace", "fail"))
        else:
            result.checks.append(_check("hf_publish_read_only", "fail"))
        allowed = _PUBLISH_PERMISSIONS
    else:
        result.checks.append(
            _check("hf_download_read_only", "ok")
            if scope == "read"
            else _check("hf_download_can_write", "warn")
        )
        result.checks.extend(await _gated_checks(session, token))
        allowed = _DOWNLOAD_PERMISSIONS

    if role == "write":
        result.checks.append(_check("hf_classic_write", "warn"))
    extra = sorted(permissions - allowed)
    if role == "fineGrained" and extra:
        result.checks.append(_check("hf_extra_permissions", "warn", permissions=", ".join(extra)))

    result.ok = not any(check.status == "fail" for check in result.checks)
    return result


# --- Kaggle -------------------------------------------------------------------


async def _test_kaggle(token: str) -> CredentialTest:
    result = CredentialTest(name=credentials.KAGGLE_TOKEN_SECRET, ok=False, checked_at=utcnow())
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(
                _KAGGLE_AUTH_PROBE, headers={"Authorization": f"Bearer {token}"}
            )
    except httpx.HTTPError:
        result.checks.append(_check("kaggle_unreachable", "unknown"))
        return result
    if response.status_code in {200, 403}:
        result.checks.append(_check("kaggle_authenticated", "ok"))
        result.ok = True
    elif response.status_code == 401:
        result.checks.append(_check("kaggle_invalid", "fail"))
    else:
        result.checks.append(_check("kaggle_unreachable", "unknown"))
    return result


async def check_credential(session: AsyncSession, name: str) -> CredentialTest | None:
    """Kayitli token'i sinar; tanimli degilse None."""
    if name == credentials.HF_TOKEN_SECRET:
        token = await credentials.get_hf_token()
    elif name == credentials.HF_PUBLISH_TOKEN_SECRET:
        token = await credentials.get_hf_publish_token()
    elif name == credentials.KAGGLE_TOKEN_SECRET:
        token = await credentials.get_kaggle_token()
    else:
        return None
    if not token:
        return None
    if name == credentials.KAGGLE_TOKEN_SECRET:
        result = await _test_kaggle(token)
    else:
        result = await _test_hf(session, name, token)
    log.info("credentials.tested", secret=name, ok=result.ok)
    return result
