"""Application error types and HTTP mappings."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base of all application errors.

    `code` is a fixed machine-readable string; the frontend uses it as a
    translation key. `message` is the Turkish user-facing text.
    """

    status_code: int = 400
    code: str = "app_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        detail: dict[str, Any] | None = None,
        status_code: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code
        self.detail = detail or {}
        # HTTP headers to add to the response (for example `Retry-After` for 429).
        self.headers = headers or {}


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class ValidationError(AppError):
    status_code = 422
    code = "validation_error"


class AuthenticationError(AppError):
    status_code = 401
    code = "unauthenticated"


class ForbiddenError(AppError):
    status_code = 403
    code = "forbidden"


class PreconditionError(AppError):
    """Operation blocked by a business rule (for example a failed VRAM preflight)."""

    status_code = 409
    code = "precondition_failed"


class InvalidStateTransition(AppError):
    status_code = 409
    code = "invalid_state_transition"


class RateLimitedError(AppError):
    """Too many attempts. Returned with a `Retry-After` header."""

    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str, *, retry_after: int, code: str | None = None) -> None:
        retry_after = max(1, int(retry_after))
        super().__init__(
            message,
            code=code,
            detail={"retry_after_seconds": retry_after},
            headers={"Retry-After": str(retry_after)},
        )
        self.retry_after = retry_after


class ResourceExhaustedError(AppError):
    status_code = 507
    code = "resource_exhausted"
