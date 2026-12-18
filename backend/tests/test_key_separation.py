"""Key separation and rotation.

A single `SECRET_KEY` used to sign sessions and job tokens and also provided the
encryption key for stored secrets: changing the key made stored HF tokens, webhook
secrets and MFA secrets unreadable. Now encryption uses `ENCRYPTION_KEY`, and
signatures use purpose-specific subkeys derived from `SECRET_KEY`; previous keys are
accepted during rotation.
"""

from __future__ import annotations

import base64
import uuid
from typing import Any

import jwt
import pytest
from app.core import crypto, security
from app.core.config import Settings, settings
from app.core.errors import AuthenticationError
from cryptography.fernet import Fernet
from pydantic import SecretStr

from .conftest import requires_docker

OLD = "a" * 40
NEW = "b" * 40


def _legacy_fernet(master: str, purpose: bytes = crypto._INFO) -> Fernet:
    """The encryptor of the pre-separation code: HKDF from SECRET_KEY."""
    return Fernet(base64.urlsafe_b64encode(crypto.hkdf(master.encode(), purpose)))


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    def set_keys(**values: Any) -> None:
        for name in (
            "secret_key",
            "encryption_key",
            "secret_key_previous",
            "encryption_key_previous",
        ):
            monkeypatch.setattr(settings, name, SecretStr(values.get(name, "")))
        monkeypatch.setattr(
            settings,
            "accept_legacy_token_signatures",
            values.get("accept_legacy", True),
        )

    return set_keys


# --- Encryption ---------------------------------------------------------------


def test_without_an_encryption_key_old_records_still_decrypt(keys) -> None:  # type: ignore[no-untyped-def]
    keys(secret_key=OLD)
    stored = _legacy_fernet(OLD).encrypt(b"hf_eski_token")
    assert crypto.decrypt_secret(stored) == "hf_eski_token"
    # A new record uses the same key too: an install without ENCRYPTION_KEY does not change.
    assert _legacy_fernet(OLD).decrypt(crypto.encrypt_secret("x")) == b"x"


def test_a_new_encryption_key_reads_old_records_and_rotates_them(keys) -> None:  # type: ignore[no-untyped-def]
    keys(secret_key=OLD)
    stored = _legacy_fernet(OLD).encrypt(b"hf_eski_token")
    keys(secret_key=OLD, encryption_key=NEW)
    assert crypto.decrypt_secret(stored) == "hf_eski_token"
    rotated = crypto.rotate_ciphertext(stored)
    assert rotated is not None
    assert _legacy_fernet(NEW).decrypt(rotated) == b"hf_eski_token"
    # The new encryption is not tied to SECRET_KEY: still readable after the session key rotates.
    fresh = crypto.encrypt_secret("hf_yeni")
    keys(secret_key="c" * 40, encryption_key=NEW)
    assert crypto.decrypt_secret(fresh) == "hf_yeni"


def test_the_previous_encryption_key_is_accepted_during_rotation(keys) -> None:  # type: ignore[no-untyped-def]
    keys(secret_key=OLD, encryption_key=NEW)
    stored = crypto.encrypt_secret("webhook-sirri")
    keys(secret_key=OLD, encryption_key="d" * 40, encryption_key_previous=NEW)
    assert crypto.decrypt_secret(stored) == "webhook-sirri"
    keys(secret_key=OLD, encryption_key="d" * 40)
    assert crypto.decrypt_secret(stored) is None, "unreadable once the previous key is removed"


def test_a_wrong_key_never_corrupts_a_record(keys) -> None:  # type: ignore[no-untyped-def]
    keys(secret_key=OLD, encryption_key=NEW)
    stored = crypto.encrypt_secret("sir")
    keys(secret_key="e" * 40, encryption_key="f" * 40)
    assert crypto.rotate_ciphertext(stored) is None


# --- Signature ----------------------------------------------------------------


def test_session_and_job_tokens_use_separate_derived_keys(keys) -> None:  # type: ignore[no-untyped-def]
    keys(secret_key=OLD)
    session_key = security.signing_keys("access")[0]
    job_key = security.signing_keys("job")[0]
    assert session_key != job_key
    assert OLD not in (session_key, job_key), "the raw key no longer signs"
    token = security.create_job_token("j1", "r1")
    with pytest.raises(jwt.InvalidSignatureError):
        jwt.decode(token, session_key, algorithms=[settings.jwt_algorithm])
    assert security.decode_token(token, expected_type="job")["run_id"] == "r1"


def test_tokens_signed_with_the_raw_key_are_accepted_only_during_transition(keys) -> None:  # type: ignore[no-untyped-def]
    """Tokens of running jobs were signed with the raw key before the deployment."""
    keys(secret_key=OLD)
    legacy = jwt.encode(
        {"sub": "job:j1", "type": "job", "job_id": "j1", "run_id": "r1", "exp": 9_999_999_999},
        OLD,
        algorithm=settings.jwt_algorithm,
    )
    assert security.decode_token(legacy, expected_type="job")["job_id"] == "j1"
    keys(secret_key=OLD, accept_legacy=False)
    with pytest.raises(AuthenticationError):
        security.decode_token(legacy, expected_type="job")


def test_the_previous_secret_key_keeps_sessions_alive_during_rotation(keys) -> None:  # type: ignore[no-untyped-def]
    keys(secret_key=OLD)
    token = security.create_access_token(str(uuid.uuid4()), roles=["researcher"])
    keys(secret_key=NEW, secret_key_previous=OLD)
    assert security.decode_token(token, expected_type="access")["roles"] == ["researcher"]
    keys(secret_key=NEW)
    with pytest.raises(AuthenticationError):
        security.decode_token(token, expected_type="access")


# --- MFA recovery codes -------------------------------------------------------


def test_recovery_codes_hashed_with_the_old_key_still_verify(keys) -> None:  # type: ignore[no-untyped-def]
    from app.services import mfa

    keys(secret_key=OLD)
    old_hash = mfa.recovery_hash("abcd-efgh-ij")
    keys(secret_key=OLD, encryption_key=NEW)
    assert mfa.recovery_hash("abcd-efgh-ij") != old_hash
    assert old_hash in mfa.recovery_hashes("abcd-efgh-ij")


# --- Production setting -------------------------------------------------------


def _prod(**overrides: Any) -> None:
    Settings(
        environment="prod",
        secret_key=SecretStr("s" * 40),
        seed_admin_password=SecretStr("Guclu-Parola-123456"),
        postgres_password=SecretStr("p" * 24),
        minio_root_password=SecretStr("m" * 24),
        redis_password=SecretStr("r" * 24),
        seed_demo_users=False,
        cors_origins="https://akort.ofis",
        **overrides,
    )


@pytest.mark.parametrize("value", ["kisa", "s" * 40])
def test_prod_refuses_a_weak_or_reused_encryption_key(value: str) -> None:
    with pytest.raises(ValueError, match="ENCRYPTION_KEY"):
        _prod(encryption_key=SecretStr(value))


# --- Bulk migration of records (real database) ------------------------------


@pytest.mark.integration
@requires_docker
async def test_rotate_all_moves_every_stored_secret(seeded: dict[str, Any], keys) -> None:  # type: ignore[no-untyped-def]
    from app.db.session import session_scope
    from app.models.identity import SecretReference
    from app.services.secret_rotation import rotate_all
    from sqlalchemy import select

    keys(secret_key=OLD)
    name = f"test-rotation-{uuid.uuid4().hex[:6]}"
    async with session_scope() as session:
        session.add(
            SecretReference(
                name=name, provider="managed", ciphertext=crypto.encrypt_secret("hf_rotasyon")
            )
        )
    keys(secret_key=OLD, encryption_key=NEW)
    report = await rotate_all()
    assert report["rotated"].get("credentials", 0) >= 1
    async with session_scope() as session:
        row = (
            await session.execute(select(SecretReference).where(SecretReference.name == name))
        ).scalar_one()
        assert _legacy_fernet(NEW).decrypt(row.ciphertext or b"") == b"hf_rotasyon"
        await session.delete(row)
