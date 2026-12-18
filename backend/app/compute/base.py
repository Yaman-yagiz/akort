"""ComputeProvider interface (Section 4.1 / 6.6).

Abstract interface; the first and only real implementation is `local-docker`. There is
also a `mock` implementation for testing the UI and orchestration flow end to end on
machines without a GPU. Both are fully implemented; mock does NOT REPLACE the real
runner.

A remote provider (DGX/Slurm/K8s) is NOT IMPLEMENTED in this version (Section 18);
the interface is kept thin.
"""

from __future__ import annotations

import codecs
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")


def terminal_line(text: str) -> str:
    """How the line looks in a terminal.

    Progress bars such as tqdm rewrite the line from the start with `\r`; `\n` comes only
    when the bar closes. Storing the line as is piled hundreds of updates into one
    record (host process) or turned every update into a separate log line (Docker). As
    in a terminal, only the last update is kept. Cursor/color escape sequences (the
    `ESC[A` tqdm writes for nested bars) are dropped because they show up on screen as "[A".
    """
    if "\x1b" in text:
        text = _ANSI_ESCAPE.sub("", text)
    if "\r" not in text:
        return text
    for segment in reversed(text.split("\r")):
        if segment.strip():
            return segment
    return ""


class LineAssembler:
    """Builds lines from an output stream that arrives in chunks.

    Docker log frames do not align with line boundaries: a line can arrive in two
    chunks, a chunk can carry several lines, and a multi-byte UTF-8 character can be
    split in two. Only the last update of an unclosed progress bar is kept; if `\n`
    never arrives, the line is cut at `limit` characters, so memory stays bounded.
    """

    def __init__(self, limit: int = 1024 * 1024) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending = ""
        self._limit = limit

    def feed(self, chunk: bytes) -> list[str]:
        self._pending += self._decoder.decode(chunk)
        *complete, self._pending = self._pending.split("\n")
        if "\r" in self._pending:
            cut = self._pending.rstrip("\r").rfind("\r")
            if cut >= 0:
                self._pending = self._pending[cut + 1 :]
        if len(self._pending) > self._limit:
            complete.append(self._pending)
            self._pending = ""
        return [terminal_line(line) for line in complete]

    def close(self) -> list[str]:
        self._pending += self._decoder.decode(b"", final=True)
        rest, self._pending = self._pending, ""
        return [terminal_line(rest)] if rest else []


@dataclass(frozen=True, slots=True)
class S3Credentials:
    """Job-scoped TEMPORARY S3 credentials (MinIO STS, see services/scoped_credentials.py).

    The values never go into any `repr`, log, API response or config.json; they are
    written only into the process environment the provider sets up (AWS_*).
    """

    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    session_token: str = field(repr=False)
    expires_at: datetime | None = None

    def environment(self) -> dict[str, str]:
        """AWS variables for the job process environment."""
        return {
            "AWS_ACCESS_KEY_ID": self.access_key_id,
            "AWS_SECRET_ACCESS_KEY": self.secret_access_key,
            "AWS_SESSION_TOKEN": self.session_token,
        }


@dataclass(slots=True)
class RunSpec:
    """Full definition of a training run as it comes from the platform."""

    job_id: uuid.UUID
    run_id: uuid.UUID
    template_key: str
    image_ref: str
    entrypoint: str
    config: dict[str, Any]
    workspace_path: str
    job_token: str
    mlflow_run_id: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    # Will the container report EVENTS to the platform? Training runs do;
    # jobs such as RAG embedding generation do not, because there is NO
    # `TrainingRun` behind them and the event endpoint rejects them with 404.
    #
    # The rejection was not the problem - the problem was giving the container an
    # endpoint it could not use. For every event batch
    # "[reporter] olay reddedildi: 404 · Run bulunamadi" was printed and the
    # real error got lost in that noise. B7 (the reranker never
    # ran) was noticed late for exactly this reason.
    reports_events: bool = True
    gpu_required: bool = True
    # Reservation in the memory ledger (MB, services/admission). If set, the CUDA cap is
    # derived from it: a job that exceeds its estimate is the only one to fail with OOM.
    memory_reservation_mb: int | None = None
    # NVML index of the job's card (services/gpu_devices). The container sees only this
    # card; inside it the card is `cuda:0`. None: card unknown, the container
    # gets all cards (old behaviour).
    device_index: int | None = None
    # If a model download is needed, network egress is a deliberate configuration (13.1).
    # False: the local-docker job runs on an `internal: true` network
    # (TRAINING_ISOLATED_NETWORK); on both providers Hugging Face is put into offline mode.
    allow_egress: bool = False
    # Hugging Face token (P8, services/hf_access): `none` gives no token, `download` the
    # download token (gated/private model), `publish` the publish token
    # (Hub publishing only). Every job used to get the stored token.
    hf_access: str = "none"
    timeout_seconds: int | None = None
    # Job-scoped temporary S3 credentials. None: `S3_CREDENTIAL_MODE=root` (an explicit
    # choice) or a provider that needs no credentials (mock). In `scoped` mode the real
    # provider REJECTS a spec without credentials; it does not silently fall back to root.
    s3_credentials: S3Credentials | None = field(default=None, repr=False)
    # Long-lived job (inference session): its output is written to this file, not to the
    # pipe. Once the starting runner returns nobody reads the pipe; a full pipe would
    # block the process. The container provider uses its own log store.
    log_file: str | None = None


@dataclass(slots=True)
class LaunchResult:
    container_id: str
    started: bool
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RunOutcome:
    exit_code: int
    error_code: str | None = None
    error_message: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class NodeInfo:
    hostname: str
    gpu_model: str | None
    gpu_count: int
    vram_total_mb: int
    cpu_cores: int | None = None
    ram_total_mb: int | None = None
    driver_version: str | None = None
    cuda_version: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GpuSample:
    vram_used_mb: int
    vram_total_mb: int
    # None = this host cannot measure the utilization percent (e.g. macOS does not
    # report GPU utilization without privileges). Writing 0.0 would be a made-up metric.
    utilization_percent: float | None
    temperature_c: float | None = None
    power_watts: float | None = None
    throttling: bool = False
    # What "usage" measures: nvml (the card's memory), unified-system-memory
    # (system memory usage on unified memory), process_rss (Mac: RSS of the process
    # tree). The peak memory label is built from this.
    memory_source: str | None = None


@dataclass(slots=True)
class Workload:
    """A job (container or process) that the provider started and that still exists.

    Supervision (`app/workers/supervision.py`) compares these with jobs whose runner is
    alive: a job without a runner holds memory and, in Spark's shared memory, can lock
    up the machine together with the next job.
    """

    handle: str
    job_id: str | None
    run_id: str | None
    template_key: str | None
    running: bool
    started_at: datetime | None
    # A process of the container was killed at the cgroup limit (even if the main one lives).
    # Live (2026-10-13): when TensorRT-LLM's MPI worker process died the server stayed
    # up and would have waited until the session start timeout ran out.
    oom_killed: bool = False
    memory_limit_mb: int | None = None


# Exit code contract (Section 6.1)
EXIT_SUCCESS = 0
EXIT_GENERIC_ERROR = 1
EXIT_OOM = 2
EXIT_CANCELLED = 3

# When a container exceeds host RAM (the cgroup limit or the host's own OOM) the
# kernel kills the process; Docker reports this as `OOMKilled`. It differs from a GPU OOM
# (exit 2, caught by the script): shrinking the batch is often not enough
# (model loading, data and cache live in host RAM).
HOST_OOM_CODE = "host_oom"
HOST_OOM_LIMIT_MESSAGE = (
    "The container exceeded its host RAM limit ({limit_mb} MB) and was stopped (OOMKilled)."
)
HOST_OOM_MESSAGE = "The host ran out of RAM; the kernel stopped the container (OOMKilled)."

EXIT_CODE_TO_ERROR = {
    EXIT_GENERIC_ERROR: ("runtime", "Training exited with a runtime error."),
    EXIT_OOM: ("oom", "GPU memory ran out (OOM)."),
    EXIT_CANCELLED: ("cancelled", "Training was cancelled by the user."),
}

# The unclean end of a job with a cancel request. Both providers (process and
# container) produce the same text; the UI recognises it with
# `services/failure_text`.
CANCEL_SIGNAL_MESSAGE = (
    "Training was cancelled, but the process did not exit cleanly ({reason}); the "
    "checkpoint at cancellation may not have been written. The last uploaded checkpoint "
    "is valid."
)
CANCEL_CRASH_MESSAGE = (
    "The training process crashed during cancellation (exit code {code}); the "
    "cancellation checkpoint may not have been written."
)


def cancel_signal_reason(*, forced: bool, grace_seconds: int | None, signal_number: int) -> str:
    """The parenthesised part of `CANCEL_SIGNAL_MESSAGE`: forced, or by a signal."""
    if forced:
        return f"no exit within {grace_seconds} s, force-killed"
    return f"terminated by signal {signal_number}"


def is_host_oom(outcome: RunOutcome) -> bool:
    """Did the kernel stop the container (host RAM, not the GPU)?"""
    return bool((getattr(outcome, "detail", None) or {}).get("host_oom"))


def host_oom_message(outcome: RunOutcome) -> str | None:
    """Summary of a host RAM overrun; None if there was none."""
    if not is_host_oom(outcome):
        return None
    limit = (getattr(outcome, "detail", None) or {}).get("memory_limit_mb")
    return HOST_OOM_LIMIT_MESSAGE.format(limit_mb=int(limit)) if limit else HOST_OOM_MESSAGE


class ComputeProvider(ABC):
    """Provider that manages the lifecycle of training containers."""

    kind: str

    @abstractmethod
    async def describe_node(self) -> NodeInfo:
        """Hardware info of this node."""

    @abstractmethod
    async def launch(self, spec: RunSpec) -> LaunchResult:
        """Starts the training container."""

    @abstractmethod
    def stream_logs(self, container_id: str) -> AsyncIterator[str]:
        """Streams the container's stdout/stderr lines (async generator)."""

    @abstractmethod
    async def wait(self, container_id: str) -> RunOutcome:
        """Waits until the container finishes and returns the result."""

    @abstractmethod
    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:
        """Sends SIGTERM; SIGKILL if the grace period runs out (Section 6.1)."""

    @abstractmethod
    async def cleanup(self, container_id: str) -> None:
        """Cleans up container resources."""

    @abstractmethod
    async def sample_gpu(self, device_index: int | None = None) -> GpuSample | None:
        """Instant GPU telemetry; None if there is no GPU."""

    async def sample_job_memory(self, container_id: str) -> int | None:
        """Current host memory of the job (MB); None if it cannot be measured.

        Reclaimable file cache is not counted: what fills the job container's RAM
        limit is anonymous and shared memory. Default: no measurement
        (mock and local process providers).
        """
        return None

    @abstractmethod
    async def image_fingerprint(self, image_ref: str) -> dict[str, Any]:
        """The IMMUTABLE identity of the image that ran.

        `image_ref` is a TAG (`akort/training-text-classification:1`) and
        tags move: the same tag can point to two different images in two runs.
        As long as the repro bundle carries only the tag, the claim "I ran in the
        same environment" CANNOT BE VERIFIED.

        The returned dict carries at least `ref` and `resolved`. If `resolved` is
        False, `reason` says why it could not be resolved - this is not an error, but
        it must be recorded: the reproducibility verdict depends on it.
        """

    async def list_workloads(self) -> list[Workload]:
        """Jobs this provider started that still exist.

        Default: none (the mock provider starts no real process).
        """
        return []

    async def tail_logs(self, handle: str, *, lines: int = 200) -> str:
        """Tail of the job's output (for inference sessions). Default: none."""
        return ""

    async def terminate(self, handle: str, *, grace_seconds: int) -> None:
        """Stops the job and releases its resources (SIGTERM, SIGKILL on timeout).

        Must work even when the runner that started the job is gone (another worker
        process, a restarted worker).
        """
        await self.cancel(handle, grace_seconds=grace_seconds)
        await self.cleanup(handle)

    async def is_available(self) -> bool:
        try:
            await self.describe_node()
        except Exception:
            return False
        return True
