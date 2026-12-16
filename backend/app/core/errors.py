"""Uygulama hata tipleri ve HTTP eslemeleri."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Tum uygulama hatalarinin temeli.

    `code` makine tarafindan okunabilir sabit bir dizedir; frontend bunu
    ceviri anahtari olarak kullanir. `message` Turkce kullanici metnidir.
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
        # Yanita eklenecek HTTP basliklari (ornegin 429 icin `Retry-After`).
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
    """Is kurali geregi engellenen islem (ornegin VRAM on-ucus basarisiz)."""

    status_code = 409
    code = "precondition_failed"


class InvalidStateTransition(AppError):
    status_code = 409
    code = "invalid_state_transition"


class RateLimitedError(AppError):
    """Cok fazla deneme. `Retry-After` basligi ile doner."""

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
