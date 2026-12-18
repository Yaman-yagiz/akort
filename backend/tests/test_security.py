"""Security tests: password, token, redaction (Section 13)."""

from __future__ import annotations

import pytest
from app.core.errors import AuthenticationError
from app.core.logging import SecretRedactor, redact
from app.core.security import (
    create_access_token,
    create_job_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)


def test_password_hash_roundtrip() -> None:
    hashed = hash_password("cok-gizli-parola")
    assert hashed != "cok-gizli-parola"
    assert hashed.startswith("$argon2")
    assert verify_password("cok-gizli-parola", hashed)
    assert not verify_password("yanlis-parola", hashed)


def test_password_hashes_are_salted() -> None:
    assert hash_password("ayni") != hash_password("ayni")


def test_verify_handles_corrupt_hash() -> None:
    assert not verify_password("x", "bozuk-hash")


def test_access_token_carries_roles() -> None:
    token = create_access_token("user-1", roles=["researcher"])
    payload = decode_token(token, expected_type="access")
    assert payload["sub"] == "user-1"
    assert payload["roles"] == ["researcher"]


def test_token_type_is_enforced() -> None:
    access = create_access_token("user-1", roles=[])
    with pytest.raises(AuthenticationError):
        decode_token(access, expected_type="refresh")


def test_refresh_token_has_unique_jti() -> None:
    _, jti_a, _ = create_refresh_token("user-1")
    _, jti_b, _ = create_refresh_token("user-1")
    assert jti_a != jti_b


def test_job_token_is_bound_to_run() -> None:
    """A job token can only write to its own run (Section 6.1)."""
    token = create_job_token("job-1", "run-1")
    payload = decode_token(token, expected_type="job")
    assert payload["job_id"] == "job-1"
    assert payload["run_id"] == "run-1"


def test_invalid_token_rejected() -> None:
    with pytest.raises(AuthenticationError):
        decode_token("bozuk.token.degeri", expected_type="access")


def test_secret_redaction_masks_known_keys() -> None:
    redactor = SecretRedactor()
    event = {"password": "gizli", "api_key": "abc", "message": "normal"}
    result = redactor(None, "", dict(event))
    assert result["password"] == "***REDACTED***"
    assert result["api_key"] == "***REDACTED***"
    assert result["message"] == "normal"


def test_redact_function_is_importable_for_log_lines() -> None:
    assert redact("acik metin") == "acik metin"
