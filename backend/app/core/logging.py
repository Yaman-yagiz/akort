"""Yapilandirilmis (JSON) loglama ve sir redaksiyonu.

Her log satiri `request_id` ve varsa `job_id` korelasyon alanlarini tasir
(Bolum 15.2). Redaksiyon filtresi, konfigurasyondaki sir degerlerini ve
bilinen anahtar isimlerini maskeler (Bolum 13.1).
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import MutableMapping
from contextvars import ContextVar
from typing import Any

import structlog

from app.core.config import settings

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
job_id_var: ContextVar[str | None] = ContextVar("job_id", default=None)
user_id_var: ContextVar[str | None] = ContextVar("user_id", default=None)

_REDACT_KEY_PATTERN = re.compile(
    r"(password|secret|token|api[_-]?key|authorization|access[_-]?key|credential)",
    re.IGNORECASE,
)
_REDACTED = "***REDACTED***"


def _secret_values() -> list[str]:
    values: list[str] = []
    for name in (
        "secret_key",
        "postgres_password",
        "minio_root_password",
        "hf_token",
        "seed_admin_password",
        "metrics_token",
    ):
        secret = getattr(settings, name, None)
        if secret is None:
            continue
        raw = secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret)
        if raw and len(raw) >= 6:
            values.append(raw)
    return values


class SecretRedactor:
    """structlog processor: anahtar adina ve bilinen sir degerlerine gore maskeler."""

    def __init__(self) -> None:
        self._values = _secret_values()

    def __call__(
        self, _logger: Any, _name: str, event_dict: MutableMapping[str, Any]
    ) -> MutableMapping[str, Any]:
        for key in list(event_dict.keys()):
            if _REDACT_KEY_PATTERN.search(key):
                event_dict[key] = _REDACTED
                continue
            value = event_dict[key]
            if isinstance(value, str) and value:
                event_dict[key] = self.scrub(value)
        return event_dict

    def scrub(self, text: str) -> str:
        for secret in self._values:
            if secret in text:
                text = text.replace(secret, _REDACTED)
        return text


_redactor = SecretRedactor()


def redact(text: str) -> str:
    """Serbest metni (ornegin container log satirini) redakte eder."""
    return _redactor.scrub(text)


def _add_correlation(
    _logger: Any, _name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    if (rid := request_id_var.get()) is not None:
        event_dict.setdefault("request_id", rid)
    if (jid := job_id_var.get()) is not None:
        event_dict.setdefault("job_id", jid)
    if (uid := user_id_var.get()) is not None:
        event_dict.setdefault("user_id", uid)
    return event_dict


def _add_trace_context(
    logger: Any, name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    # Gec ice aktarma: telemetry bu modulu ice aktarir.
    from app.core.telemetry import add_trace_context

    return add_trace_context(logger, name, event_dict)


def configure_logging() -> None:
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level, logging.INFO),
    )
    for noisy in ("uvicorn.access", "botocore", "aiobotocore", "urllib3", "docker"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    renderer: Any = (
        structlog.processors.JSONRenderer()
        if settings.log_format == "json"
        else structlog.dev.ConsoleRenderer(colors=True)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            _add_correlation,
            _add_trace_context,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            _redactor,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level, logging.INFO)
        ),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
