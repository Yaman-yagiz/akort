"""Guvenlik yardimcilarinin saf birim testleri (Docker gerektirmez)."""

from __future__ import annotations

import uuid

import pytest
from app.api.v1.models import _is_safe_key
from app.api.v1.rag import _hub_model_ref
from app.api.v1.stream import SYSTEM_SCOPE, _scope_for_path
from app.core.errors import RateLimitedError, ValidationError
from app.core.metrics import _parse_networks
from app.core.rate_limit import SlidingWindowLimiter, hashed_key


@pytest.mark.parametrize(
    "value",
    [
        "sentence-transformers/all-MiniLM-L6-v2",
        "BAAI/bge-m3",
        "intfloat/multilingual-e5-base",
        "gpt2",
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    ],
)
def test_hub_model_ref_accepts_hub_ids(value: str) -> None:
    assert _hub_model_ref(value, field="model_ref") == value


@pytest.mark.parametrize(
    "value",
    [
        "/Users/x/model",
        "~/model",
        "./model",
        "../model",
        "org/../x",
        "org/name/extra",
        "C:\\models\\x",
        "model-version:8b1f0c3e-0000-0000-0000-000000000000",
        "org--x/name",
        "org/.hidden",
        "file:///etc/passwd",
    ],
)
def test_hub_model_ref_rejects_paths_and_internal_refs(value: str) -> None:
    with pytest.raises(ValidationError) as caught:
        _hub_model_ref(value, field="model_ref")
    assert caught.value.code == "invalid_model_ref"


def test_hub_model_ref_empty_is_none() -> None:
    assert _hub_model_ref(None, field="model_ref") is None
    assert _hub_model_ref("   ", field="model_ref") is None


@pytest.mark.parametrize(
    ("key", "safe"),
    [
        ("runs/1/checkpoints/step-5/model.safetensors", True),
        ("evaluations/abc/predictions.jsonl", True),
        ("/runs/1/x", False),
        ("runs/../x", False),
        ("runs//x", False),
        ("runs/./x", False),
        ("runs\\x", False),
        ("runs/x\n", False),
        ("", False),
    ],
)
def test_object_key_safety(key: str, safe: bool) -> None:
    assert _is_safe_key(key) is safe


def test_stream_ticket_scope_is_derived_from_the_path() -> None:
    run_id = uuid.uuid4()
    assert _scope_for_path(f"/v1/runs/{run_id}/stream") == (f"run:{run_id}", run_id)
    assert _scope_for_path("/v1/system/stream") == (SYSTEM_SCOPE, None)
    for bad in ("/v1/runs/x/stream", "/v1/datasets", f"/v1/runs/{run_id}/logs"):
        with pytest.raises(ValidationError):
            _scope_for_path(bad)


def test_metrics_network_parsing_fails_closed() -> None:
    parsed = _parse_networks("127.0.0.1/32, 10.0.0.0/8")
    assert parsed is not None and len(parsed) == 2
    assert _parse_networks("10.0.0.0/8,ag-degil") is None


async def test_a_disabled_limiter_always_allows() -> None:
    limiter = SlidingWindowLimiter(limit=0, window_seconds=60)
    decision = await limiter.hit(object(), "anahtar")
    assert decision.allowed and decision.retry_after_seconds == 0


def test_rate_limit_keys_do_not_contain_raw_identifiers() -> None:
    key = hashed_key("login:rl:ipe", "10.1.2.3", "kisi@example.com")
    assert "kisi" not in key and "10.1.2.3" not in key
    assert key == hashed_key("login:rl:ipe", "10.1.2.3", "kisi@example.com")


def test_rate_limited_error_carries_retry_after() -> None:
    error = RateLimitedError("cok", retry_after=0)
    assert error.status_code == 429
    assert error.headers == {"Retry-After": "1"}
