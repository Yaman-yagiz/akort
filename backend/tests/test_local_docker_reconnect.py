"""A job does not fail when long requests to Docker drop (docker-proxy 10 min limit).

Live (2026-10-09): because the worker reached Docker through a HAProxy-based socket
proxy, the `container.wait` request with no data flowing was cut at minute 10 with
"Response ended prematurely"; training running longer than 10 minutes was counted as
`orphaned`. If the log stream was cut during a quiet interval, later logs were lost.
"""

from __future__ import annotations

from typing import Any

import pytest
import requests


class _Container:
    def __init__(self, waits: list[Any], streams: list[list[bytes]], states: list[str]) -> None:
        self.waits = waits
        self.streams = streams
        self.states = states
        self.status = "running"
        self.attrs: dict[str, Any] = {"State": {"ExitCode": 0}, "HostConfig": {}}
        self.wait_calls: list[dict[str, Any]] = []
        self.log_calls: list[dict[str, Any]] = []

    def wait(self, **kwargs: Any) -> dict[str, Any]:
        self.wait_calls.append(kwargs)
        item = self.waits.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def reload(self) -> None:
        if self.states:
            self.status = self.states.pop(0)

    def logs(self, **kwargs: Any) -> Any:
        self.log_calls.append(kwargs)
        chunks = self.streams.pop(0)

        def gen() -> Any:
            yield from chunks
            if self.streams:  # dropped stream: the connection broke while the container was running
                raise requests.exceptions.ChunkedEncodingError("Response ended prematurely")

        return gen()


def _provider(container: _Container) -> Any:
    from app.compute.local_docker import LocalDockerProvider

    provider = LocalDockerProvider()

    class _Containers:
        def get(self, _id: str) -> _Container:
            return container

    class _Client:
        containers = _Containers()

    provider._client = _Client()
    return provider


async def test_a_dropped_wait_is_renewed_while_the_container_runs() -> None:
    container = _Container(
        waits=[
            requests.exceptions.ChunkedEncodingError("Response ended prematurely"),
            requests.exceptions.ReadTimeout("read timed out"),
            {"StatusCode": 0},
        ],
        streams=[],
        states=["running", "running", "exited", "exited"],
    )
    outcome = await _provider(container).wait("c" * 64)
    assert outcome.exit_code == 0
    assert len(container.wait_calls) == 3
    from app.compute.local_docker import WAIT_POLL_SECONDS

    assert all(call["timeout"] == WAIT_POLL_SECONDS for call in container.wait_calls)


async def test_a_wait_that_drops_after_the_exit_reads_the_exit_code() -> None:
    container = _Container(
        waits=[requests.exceptions.ChunkedEncodingError("Response ended prematurely")],
        streams=[],
        states=["exited", "exited"],
    )
    container.attrs["State"] = {"ExitCode": 3}
    outcome = await _provider(container).wait("c" * 64)
    assert outcome.exit_code == 3


async def test_a_wait_error_that_is_not_a_connection_problem_is_raised() -> None:
    container = _Container(waits=[ValueError("bug")], streams=[], states=[])
    with pytest.raises(ValueError):
        await _provider(container).wait("c" * 64)


async def test_a_broken_log_stream_resumes_without_losing_or_repeating_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.compute import local_docker

    monkeypatch.setattr(local_docker, "LOG_RECONNECT_PAUSE_SECONDS", 0.0)
    container = _Container(
        waits=[],
        streams=[
            [b"satir 1\n", b"satir 2\n"],
            # Reconnecting yields the overlapping line ("satir 2") again.
            [b"satir 2\n", b"satir 3\n", b"[INFO] stage: done\n"],
        ],
        states=["running", "exited"],
    )
    lines = [line async for line in _provider(container).stream_logs("c" * 64)]
    assert lines == ["satir 1", "satir 2", "satir 3", "[INFO] stage: done"]
    assert "since" not in container.log_calls[0]
    assert container.log_calls[1]["since"] > 0, "a dropped stream reconnects from the last line"


async def test_a_finished_container_ends_the_log_stream() -> None:
    container = _Container(waits=[], streams=[[b"tek satir\n"]], states=["exited"])
    lines = [line async for line in _provider(container).stream_logs("c" * 64)]
    assert lines == ["tek satir"]
    assert len(container.log_calls) == 1
