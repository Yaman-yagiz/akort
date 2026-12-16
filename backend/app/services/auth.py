"""Oturum acma, token yenileme ve cikis akislari."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import AuthenticationError, RateLimitedError, ValidationError
from app.core.logging import get_logger
from app.core.rate_limit import SlidingWindowLimiter, WindowDecision, hashed_key
from app.core.security import (
    create_access_token,
    create_mfa_token,
    create_refresh_token,
    decode_token,
    verify_password_async,
)
from app.db.base import utcnow
from app.models.enums import AuditResult
from app.models.identity import RefreshToken, User
from app.services import mfa
from app.services.audit import AuditAction, record_audit
from app.services.auth_provider import get_auth_provider

log = get_logger(__name__)


@dataclass(slots=True)
class TokenPair:
    access_token: str
    refresh_token: str
    user: User


@dataclass(slots=True)
class MfaChallenge:
    """Parola dogru, oturum henuz acilmadi: ikinci adim (ya da kurulumu) bekleniyor."""

    token: str
    purpose: str
    user: User


# --- Giris hiz siniri --------------------------------------------------------
#
# Uc sayac (hepsi kayan pencere, `settings.login_rate_limit_*`):
# 1. (adres, e-posta) basina DENEME: atomik sayilir, basarili giris sifirlar.
#    Asil sinir budur; esanli bir sel de ayni anda gecemez.
# 2. adres basina BASARISIZ deneme: bircok e-postayi deneyen (kimlik
#    bilgisi doldurma) saldirgana karsi. Basari sifirlamaz.
# 3. e-posta basina BASARISIZ deneme (tum adresler): adresini degistiren
#    ya da `X-Real-IP` yazan saldirgana karsi. Basari sifirlar.
# Redis erisilemezse sinir UYGULANMAZ (acik kalir) ve uyari loglanir: yerel
# parola girisi acil durum erisimidir, Redis kesintisi kimseyi disarida
# birakmamali.

_RL_PREFIX = "login:rl"


@dataclass(frozen=True, slots=True)
class _LoginKeys:
    ip_email: str
    ip: str
    email: str


def _login_keys(limiter_ip: str, email: str) -> _LoginKeys:
    return _LoginKeys(
        ip_email=hashed_key(f"{_RL_PREFIX}:ipe", limiter_ip, email),
        ip=hashed_key(f"{_RL_PREFIX}:ip", limiter_ip),
        email=hashed_key(f"{_RL_PREFIX}:em", email),
    )


def _limiters() -> tuple[SlidingWindowLimiter, SlidingWindowLimiter, SlidingWindowLimiter]:
    window = settings.login_rate_limit_window_seconds
    return (
        SlidingWindowLimiter(limit=settings.login_rate_limit_per_ip_email, window_seconds=window),
        SlidingWindowLimiter(limit=settings.login_rate_limit_per_ip, window_seconds=window),
        SlidingWindowLimiter(limit=settings.login_rate_limit_per_email, window_seconds=window),
    )


async def _redis() -> Any:
    from app.services.queue import get_redis

    return await get_redis()


async def _enforce_login_rate_limit(
    session: AsyncSession,
    keys: _LoginKeys,
    *,
    email: str,
    ip: str | None,
    user_agent: str | None,
) -> None:
    per_pair, per_ip, per_email = _limiters()
    blocked: tuple[str, str, WindowDecision] | None = None
    try:
        redis = await _redis()
        for scope, limiter, key in (("ip", per_ip, keys.ip), ("email", per_email, keys.email)):
            decision = await limiter.check(redis, key)
            if not decision.allowed:
                blocked = (scope, key, decision)
                break
        if blocked is None:
            decision = await per_pair.hit(redis, keys.ip_email)
            if not decision.allowed:
                blocked = ("ip_email", keys.ip_email, decision)
        if blocked is None:
            return
        scope, key, decision = blocked
        # Pencere basina TEK denetim kaydi: reddedilen her deneme ayri satir
        # olsaydi kaba kuvvet denetim tablosunu sisirirdi.
        first = await redis.set(
            f"{_RL_PREFIX}:audited:{key}", "1", nx=True, ex=decision.retry_after_seconds
        )
    except (RedisError, OSError) as exc:
        log.warning("auth.rate_limit_unavailable", error=str(exc))
        return

    if first:
        await record_audit(
            session,
            action=AuditAction.LOGIN_RATE_LIMITED,
            result=AuditResult.DENIED,
            actor_email=email,
            ip=ip,
            user_agent=user_agent,
            detail={
                "scope": scope,
                "attempts_in_window": decision.count,
                "window_seconds": settings.login_rate_limit_window_seconds,
                "retry_after_seconds": decision.retry_after_seconds,
            },
        )
        await session.commit()
    raise RateLimitedError(
        "Cok fazla giris denemesi. " f"{decision.retry_after_seconds} saniye sonra tekrar deneyin.",
        retry_after=decision.retry_after_seconds,
        code="login_rate_limited",
    )


async def _record_login_outcome(keys: _LoginKeys, *, success: bool) -> None:
    per_pair, per_ip, per_email = _limiters()
    try:
        redis = await _redis()
        if success:
            await per_pair.reset(redis, keys.ip_email)
            await per_email.reset(redis, keys.email)
        else:
            await per_ip.add(redis, keys.ip)
            await per_email.add(redis, keys.email)
    except (RedisError, OSError) as exc:
        log.warning("auth.rate_limit_unavailable", error=str(exc))


# --- Oturum icinde parolanin yeniden sorulmasi ----------------------------------
#
# Parola degistirme ve iki adimli dogrulamayi kurma/kapatma mevcut parolayi ister.
# Giris hiz siniri bu uclari kapsamiyordu: calinmis bir erisim belirteciyle parola
# sinirsiz denenebiliyor, hatali deneme denetime de yazilmiyordu. Sayac kullanici
# basinadir (giristeki e-posta sayaciyla ayni sinir ve pencere); dogru parola onu
# sifirlar. Redis erisilemezse sinir uygulanmaz (giristeki gibi), denetim yine yazilir.

_REAUTH_PREFIX = "reauth:rl"


def _reauth_limiter() -> SlidingWindowLimiter:
    return SlidingWindowLimiter(
        limit=settings.login_rate_limit_per_email,
        window_seconds=settings.login_rate_limit_window_seconds,
    )


async def verify_current_password(
    session: AsyncSession,
    user: User,
    password: str,
    *,
    purpose: str,
    ip: str | None,
    user_agent: str | None,
) -> None:
    """Oturumdaki kullanicinin mevcut parolasini dogrular; hatada sayar ve yazar."""
    limiter = _reauth_limiter()
    key = hashed_key(f"{_REAUTH_PREFIX}:user", str(user.id))
    redis: Any = None
    try:
        redis = await _redis()
        decision = await limiter.check(redis, key)
    except (RedisError, OSError) as exc:
        log.warning("auth.rate_limit_unavailable", error=str(exc))
        redis, decision = None, None
    if decision is not None and not decision.allowed:
        raise RateLimitedError(
            "Cok fazla hatali parola denemesi. "
            f"{decision.retry_after_seconds} saniye sonra tekrar deneyin.",
            retry_after=decision.retry_after_seconds,
            code="reauth_rate_limited",
        )
    if await verify_password_async(password, user.password_hash):
        if redis is not None:
            try:
                await limiter.reset(redis, key)
            except (RedisError, OSError) as exc:
                log.warning("auth.rate_limit_unavailable", error=str(exc))
        return
    if redis is not None:
        try:
            await limiter.add(redis, key)
        except (RedisError, OSError) as exc:
            log.warning("auth.rate_limit_unavailable", error=str(exc))
    await record_audit(
        session,
        action=AuditAction.PASSWORD_VERIFY_FAILED,
        result=AuditResult.DENIED,
        user_id=user.id,
        actor_email=user.email,
        object_type="user",
        object_id=user.id,
        ip=ip,
        user_agent=user_agent,
        detail={"purpose": purpose},
    )
    # Istek hatayla bitince oturum geri alinir; denetim kaydi kalmali.
    await session.commit()
    raise ValidationError("Mevcut parola hatali.", code="wrong_password")


async def login(
    session: AsyncSession,
    *,
    email: str,
    password: str,
    ip: str | None,
    user_agent: str | None,
    limiter_ip: str | None = None,
) -> TokenPair | MfaChallenge:
    keys = _login_keys(limiter_ip or ip or "unknown", email.lower().strip())
    await _enforce_login_rate_limit(session, keys, email=email, ip=ip, user_agent=user_agent)

    provider = get_auth_provider()
    principal = await provider.authenticate(session, email=email, password=password)
    if principal is None:
        await _record_login_outcome(keys, success=False)
        await record_audit(
            session,
            action=AuditAction.LOGIN_FAILED,
            result=AuditResult.DENIED,
            actor_email=email,
            ip=ip,
            user_agent=user_agent,
            detail={"reason": "invalid_credentials"},
        )
        # Reddedilen giris denemesi denetim kaydina KALICI olarak yazilir;
        # istek hata ile bittigi icin oturum rollback edilmeden once commit edilir.
        await session.commit()
        raise AuthenticationError("E-posta veya parola hatali.", code="invalid_credentials")

    await _record_login_outcome(keys, success=True)
    user = principal.user
    # Iki adimli dogrulama: parola dogru olsa da oturum ACILMAZ. Kod ikinci
    # adimda (`/auth/mfa/verify`), zorunlu ama kurulmamissa once kurulum.
    if user.auth_provider == "local" and user.mfa_enabled:
        return MfaChallenge(
            token=create_mfa_token(str(user.id), purpose="verify"), purpose="verify", user=user
        )
    if mfa.needs_setup(user):
        return MfaChallenge(
            token=create_mfa_token(str(user.id), purpose="setup"), purpose="setup", user=user
        )
    return await issue_tokens(session, user, roles=principal.roles, ip=ip, user_agent=user_agent)


async def issue_tokens(
    session: AsyncSession,
    user: User,
    *,
    roles: list[str],
    ip: str | None,
    user_agent: str | None,
    method: str = "password",
    detail: dict[str, Any] | None = None,
    audit: bool = True,
) -> TokenPair:
    """Oturum token'larini uretir. Parola ve SSO girisi AYNI yolu kullanir.

    Iki ayri uretim yolu olsaydi biri refresh token'i veritabanina
    kaydetmeyi unutur ve rotasyon/iptal o yolda calismazdi.

    `audit=False`: giris degil (parola degisikliginden sonra mevcut oturumun
    yenilenmesi); cagiran kendi denetim kaydini yazar.
    """
    user.last_login_at = utcnow()
    refresh, jti, expires_at = create_refresh_token(str(user.id))
    # `rt`: erisim belirtecinin bagli oldugu oturum (yenileme belirteci). Cikis o
    # oturumu kapatinca erisim belirteci de hemen gecersiz olur (`session_ended`).
    access = create_access_token(str(user.id), roles=roles, extra={"rt": jti})
    session.add(
        RefreshToken(
            user_id=user.id,
            jti=jti,
            expires_at=expires_at,
            ip=ip,
            user_agent=(user_agent or "")[:400] or None,
        )
    )
    if not audit:
        return TokenPair(access_token=access, refresh_token=refresh, user=user)
    await record_audit(
        session,
        action=AuditAction.LOGIN,
        user_id=user.id,
        actor_email=user.email,
        object_type="user",
        object_id=user.id,
        ip=ip,
        user_agent=user_agent,
        detail={"method": method, **(detail or {})},
    )
    return TokenPair(access_token=access, refresh_token=refresh, user=user)


# Dondurulmus bir yenileme belirtecinin bu sure icinde yeniden gelmesi es
# zamanli yenilemedir (iki sekme), hirsizlik degil.
REFRESH_RACE_SECONDS = 30


async def refresh_tokens(
    session: AsyncSession,
    *,
    refresh_token: str,
    ip: str | None,
    user_agent: str | None,
) -> TokenPair:
    payload = decode_token(refresh_token, expected_type="refresh")
    jti = str(payload.get("jti", ""))
    record = (
        await session.execute(select(RefreshToken).where(RefreshToken.jti == jti))
    ).scalar_one_or_none()
    if record is None or record.revoked_at is not None:
        if record is None or record.revoked_at is None or record.replaced_by_jti is None:
            # Bilinmeyen ya da cikis/parola degisikligiyle kapatilmis oturum:
            # yalnizca reddedilir. Bunu hirsizlik saymak, parola degistiren
            # kullanicinin yeni oturumunu diger cihazin eski sekmesi yuzunden
            # kapatirdi.
            raise AuthenticationError(
                "Oturum sonlandirildi. Yeniden giris yapin.", code="session_revoked"
            )
        if (utcnow() - record.revoked_at).total_seconds() < REFRESH_RACE_SECONDS:
            # Ayni tarayicinin iki sekmesi ayni anda yeniledi: ikincisi az once
            # dondurulmus belirteci gonderir. Hirsizlik sayilmaz (butun
            # oturumlar kapanirdi); yalnizca reddedilir. Arayuz diger sekmenin
            # kaydettigi yeni belirteci kullanir. Belirtec zaten dondurulmus
            # oldugu icin reddedilen taraf hicbir sey elde etmez.
            raise AuthenticationError("Oturum baska bir sekmede yenilendi.", code="refresh_race")
        # Yerine yenisi verilmis (dondurulmus) belirtec yeniden kullanildi:
        # calinmis olabilir. Kullanicinin BUTUN oturumlari kapanir (yenileme
        # belirtecleri ve verilmis erisim belirtecleri). Istek hatayla bitecek
        # ve `get_db` geri alacak: iptal hatadan ONCE kalici yazilir. Eskiden
        # geri aliniyordu ve calinmis oturum acik kaliyordu.
        if record is not None:
            await revoke_sessions(session, record.user_id)
            await record_audit(
                session,
                action=AuditAction.REFRESH_REUSED,
                result=AuditResult.DENIED,
                user_id=record.user_id,
                object_type="user",
                object_id=record.user_id,
                ip=ip,
                user_agent=user_agent,
            )
            await session.commit()
        raise AuthenticationError("Oturum gecersiz. Yeniden giris yapin.", code="refresh_reused")

    user = (
        await session.execute(select(User).where(User.id == record.user_id))
    ).scalar_one_or_none()
    if user is None or not user.is_active:
        raise AuthenticationError("Kullanici pasif.", code="user_inactive")
    # Rolu icin MFA zorunlu hale gelmis (politika sonradan acildi) ve kurmamis:
    # oturum yenilenmez; yeniden giriste kurulum istenir.
    if mfa.needs_setup(user):
        raise AuthenticationError(
            "Iki adimli dogrulama zorunlu. Yeniden giris yapip kurun.",
            code="mfa_setup_required",
        )

    new_refresh, new_jti, expires_at = create_refresh_token(str(user.id))
    record.revoked_at = utcnow()
    record.replaced_by_jti = new_jti
    session.add(
        RefreshToken(
            user_id=user.id,
            jti=new_jti,
            expires_at=expires_at,
            ip=ip,
            user_agent=(user_agent or "")[:400] or None,
        )
    )
    access = create_access_token(str(user.id), roles=user.role_names, extra={"rt": new_jti})
    await record_audit(
        session,
        action=AuditAction.TOKEN_REFRESH,
        user_id=user.id,
        actor_email=user.email,
        ip=ip,
        user_agent=user_agent,
    )
    return TokenPair(access_token=access, refresh_token=new_refresh, user=user)


# Bir erisim belirtecinin oturumu, yenilemelerle dondurulmus bir zincirin
# ucundadir; erisim belirtecinin omru (ACCESS_TOKEN_TTL_MINUTES) icinde zincir
# birkac halkayi gecmez.
SESSION_CHAIN_MAX = 8


async def session_ended(session: AsyncSession, jti: str) -> bool:
    """Erisim belirtecinin bagli oldugu oturum kapatildi mi (cikis, parola degisikligi).

    Yenileme belirteci dondurulunce (`replaced_by_jti`) oturum yenisiyle surer;
    zincirin ucu yerine yenisi konmadan iptal edildiyse oturum bitmistir.
    Eskiden cikista yalnizca yenileme belirteci iptal ediliyordu; erisim
    belirteci suresi dolana kadar (30 dk) calismaya devam ediyordu.
    """
    for _ in range(SESSION_CHAIN_MAX):
        row = (
            await session.execute(
                select(RefreshToken.revoked_at, RefreshToken.replaced_by_jti).where(
                    RefreshToken.jti == jti
                )
            )
        ).one_or_none()
        if row is None or row.revoked_at is None:
            return False
        if not row.replaced_by_jti:
            return True
        jti = row.replaced_by_jti
    return False


async def logout(
    session: AsyncSession,
    *,
    refresh_token: str | None,
    user: User,
    ip: str | None,
    user_agent: str | None,
    session_jti: str | None = None,
) -> None:
    """Bu oturumu kapatir: yenileme belirteci ve ona bagli erisim belirteci gecersiz.

    Govdedeki yenileme belirteci cagirana aitse o oturum, degilse (kaybolmus,
    baskasinin) istegi yapan erisim belirtecinin oturumu (`rt`) kapanir.
    """
    body_jti = ""
    if refresh_token:
        try:
            payload = decode_token(refresh_token, expected_type="refresh")
        except AuthenticationError:
            payload = {}
        body_jti = str(payload.get("jti", ""))
    for jti in (body_jti, session_jti or ""):
        if not jti:
            continue
        record = (
            await session.execute(select(RefreshToken).where(RefreshToken.jti == jti))
        ).scalar_one_or_none()
        # Yalnizca cagiranin oturumu: eskiden sahibine bakilmiyordu ve baska
        # bir kullanicinin belirteciyle onun oturumu kapatilabiliyordu.
        if record is None or record.user_id != user.id:
            continue
        if record.revoked_at is None:
            record.revoked_at = utcnow()
        break
    await record_audit(
        session,
        action=AuditAction.LOGOUT,
        user_id=user.id,
        actor_email=user.email,
        ip=ip,
        user_agent=user_agent,
    )


async def revoke_sessions(session: AsyncSession, user_id: uuid.UUID) -> None:
    """Kullanicinin butun oturumlarini kapatir.

    Yenileme belirtecleri iptal edilir ve `sessions_revoked_at` damgalanir:
    bu andan once verilmis erisim belirtecleri de reddedilir
    (`api/deps.get_current_user`). Yalnizca yenileme belirteclerini iptal
    etmek, ele gecirilmis bir erisim belirtecini 30 dakika daha gecerli
    birakirdi. API belirtecleri ayri kimliklerdir; ayarlardan iptal edilir.
    """
    now = utcnow()
    rows = (
        await session.execute(
            select(RefreshToken).where(
                RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None)
            )
        )
    ).scalars()
    for row in rows:
        row.revoked_at = now
    user = await session.get(User, user_id)
    if user is not None:
        user.sessions_revoked_at = now
    await session.flush()
