"""Queue security: JSON job records and a password-protected Redis (docs/security.md P2).

arq's default is pickle: the worker runs the object inside the record it reads
from the queue. Redis had no password and training containers with egress on were
on the same network: a model's loading code could write a record to the queue and
run code on the worker (the Docker socket, hence the host).
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from .conftest import requires_docker


class _Payload:
    """A pickle payload that writes a file when opened (the attacker's record)."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[Any, ...]:
        return (Path.write_text, (self.marker, "calisti"))


def test_a_pickled_record_is_refused_not_executed(tmp_path: Path) -> None:
    from app.services.queue import job_deserializer

    marker = tmp_path / "pwned"
    raw = pickle.dumps({"f": "run_training_job", "a": [_Payload(marker)], "k": {}, "t": 1})
    with pytest.raises(ValueError):
        job_deserializer(raw)
    assert not marker.exists()


def test_workers_and_producers_share_the_json_serializer() -> None:
    from app.services import queue
    from app.workers.cpu_worker import WorkerSettings as Cpu
    from app.workers.gpu_worker import WorkerSettings as Gpu

    for settings_class in (Gpu, Cpu):
        assert settings_class.job_serializer is queue.job_serializer
        assert settings_class.job_deserializer is queue.job_deserializer
    source = Path(queue.__file__).read_text(encoding="utf-8")
    assert "job_serializer=job_serializer" in source
    assert "job_deserializer=job_deserializer" in source


def test_the_redis_password_reaches_every_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import settings
    from app.services import queue

    monkeypatch.setattr(settings, "redis_password", SecretStr("p" * 24))
    assert queue.redis_settings(queue.QUEUE_GPU).password == "p" * 24
    monkeypatch.setattr(settings, "redis_password", SecretStr(""))
    assert queue.redis_settings(queue.QUEUE_GPU).password is None


@pytest.mark.integration
@requires_docker
async def test_an_enqueued_job_is_stored_as_json_and_found_by_the_sweeper() -> None:
    import uuid

    from app.services.orphan import _training_jobs_in_broker
    from app.services.queue import QUEUE_GPU, enqueue, get_redis
    from arq.constants import job_key_prefix

    job_id = str(uuid.uuid4())
    arq_id = await enqueue("run_training_job", job_id, queue=QUEUE_GPU)
    assert arq_id is not None
    redis = await get_redis()
    try:
        raw = await redis.get(job_key_prefix + arq_id)
        record = json.loads(raw)
        assert record["f"] == "run_training_job"
        assert record["a"] == [job_id]
        # The orphan sweeper reads the queue with the same pair.
        assert job_id in (await _training_jobs_in_broker() or set())
    finally:
        await redis.delete(job_key_prefix + arq_id)
        await redis.zrem(QUEUE_GPU, arq_id)


@pytest.mark.integration
@requires_docker
async def test_redis_with_a_password_refuses_clients_without_it() -> None:
    """Redis in compose comes up with `requirepass`; a client without a password is rejected."""
    from redis.asyncio import Redis
    from redis.exceptions import AuthenticationError, ResponseError
    from testcontainers.redis import RedisContainer

    password = os.urandom(12).hex()
    with RedisContainer("valkey/valkey:8.1-alpine", password=password) as container:
        host = container.get_container_host_ip()
        port = int(container.get_exposed_port(6379))
        anonymous = Redis(host=host, port=port)
        with pytest.raises((AuthenticationError, ResponseError)):
            await anonymous.set("x", "1")
        await anonymous.aclose()
        client = Redis(host=host, port=port, password=password)
        assert await client.ping()
        await client.aclose()
