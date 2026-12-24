"""`local-process` ComputeProvider — runs training on the HOST as a child process.

Why it exists: Docker cannot reach the GPU on macOS (there is no MPS passthrough). On
Apple Silicon the only way to do real training is to run it on the host instead of in a
container.

Security boundaries are the SAME as the container runner's:
  - The script to run comes from the template registry versioned in the repo;
    no string from the user is ever executed as a command.
  - The script path is validated against an allowlist and cannot leave the repo root.
  - The process starts in its own working directory with a limited set of environment
    variables; NO shell is used.

Deployment note: when this provider is used, the worker itself must also run on the
host (`make worker-host`). If it runs inside a container, the provider fails with a
clear error.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import shutil
import signal
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.compute import egress
from app.compute.base import (
    CANCEL_CRASH_MESSAGE,
    CANCEL_SIGNAL_MESSAGE,
    EXIT_CANCELLED,
    EXIT_CODE_TO_ERROR,
    EXIT_SUCCESS,
    ComputeProvider,
    GpuSample,
    LaunchResult,
    NodeInfo,
    RunOutcome,
    RunSpec,
    Workload,
    cancel_signal_reason,
    terminal_line,
)
from app.core.config import settings
from app.core.logging import get_logger
from app.core.paths import find_directory
from app.services import scoped_credentials
from app.services.credentials import hf_token_for

log = get_logger(__name__)

STDOUT_LIMIT_BYTES = 1024 * 1024


def _in_container() -> bool:
    if Path("/.dockerenv").exists():
        return True
    try:
        with open("/proc/1/cgroup", encoding="utf-8") as handle:
            return "docker" in handle.read() or "containerd" in handle.read()
    except OSError:
        return False


def _training_root() -> Path:
    root = find_directory("training")
    if root is None:
        raise FileNotFoundError(
            "training/ directory not found. The local-process provider must be run from "
            "the repository root."
        )
    return root


_LLAMA_CPP_TEMPLATES = frozenset({"export-gguf", "export-ollama-modelfile"})


def _assert_llama_cpp_paths(template_key: str) -> None:
    """Do the llama.cpp paths really exist on the HOST?

    The API gate can only check that the setting is filled in: that code runs in a
    container and cannot see host paths. The existence check belongs here, on the
    machine where the paths mean something.
    """
    if template_key not in _LLAMA_CPP_TEMPLATES:
        return
    missing = [
        f"{name}={value or '(bos)'}"
        for name, value in (
            ("LLAMA_CPP_DIR", settings.llama_cpp_dir),
            ("LLAMA_QUANTIZE", settings.llama_quantize),
        )
        if not value or not Path(value).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"GGUF export requires llama.cpp; these path(s) were not found: "
            f"{', '.join(missing)}. Setup: brew install llama.cpp, clone the "
            "llama.cpp repository and set the paths in .env."
        )
    converter = Path(settings.llama_cpp_dir) / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise FileNotFoundError(
            f"No converter in the llama.cpp repository: {converter}. "
            "LLAMA_CPP_DIR must point to the llama.cpp SOURCE repository."
        )


def _resolve_entrypoint(spec: RunSpec) -> list[str]:
    """Turns the template's entrypoint into a SAFE argument list.

    `entrypoint` comes only from the registry and has the form `python -u /app/<script>`.
    The `/app` path inside the container maps to the host directory `training/<template>/`.
    """
    parts = shlex.split(spec.entrypoint)
    if not parts or parts[0] != "python":
        raise PermissionError(
            f"Unsupported entrypoint: {spec.entrypoint!r}. "
            "Only python entry points from the template registry are run."
        )
    script = parts[-1]
    if not script.startswith("/app/") or ".." in script:
        raise PermissionError(f"Invalid script path: {script!r}")

    filename = Path(script).name
    root = _training_root()
    template_dir = _TEMPLATE_DIRECTORIES.get(spec.template_key)
    if template_dir is None:
        raise PermissionError(
            f"Template '{spec.template_key}' cannot run with local-process "
            "(no directory mapping defined)."
        )
    resolved = (root / template_dir / filename).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Training script not found: {resolved}")
    _assert_llama_cpp_paths(spec.template_key)
    if root.resolve() not in resolved.parents:
        raise PermissionError("Script path points outside training/.")
    return [_training_python(), "-u", str(resolved)]


def llama_server_path() -> str | None:
    """Host `llama-server`: the configured path, else PATH (Homebrew). None if not found."""
    configured = (settings.llama_server_bin or "").strip()
    if configured:
        return configured if os.path.isfile(configured) else None
    return shutil.which("llama-server")


def _hf_cache_dir() -> Path:
    """Shared Hugging Face cache on the host."""
    root = Path(settings.host_workspace_root).expanduser().resolve()
    cache = root / "hf-cache"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _training_python() -> str:
    """Python interpreter that runs the training script.

    Training dependencies (torch, transformers, peft) live in a virtual environment
    SEPARATE from the API environment: bloating the API image by several GB makes no
    sense and risks version conflicts. If `TRAINING_PYTHON` is set it is used,
    otherwise the worker's own interpreter.

    Like the `training/` allowlist, the path does NOT come from the user; it is read
    only from the deployment configuration.
    """
    configured = (settings.training_python or "").strip()
    if not configured:
        return sys.executable
    candidate = Path(configured).expanduser()
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise FileNotFoundError(
            f"TRAINING_PYTHON is not executable: {candidate}. "
            "For the Apple Silicon setup: make setup-training-host"
        )
    return str(candidate)


# Template key -> directory under training/. Acts as the allowlist.
_TEMPLATE_DIRECTORIES: dict[str, str] = {
    "llm-sft-lora": "llm_sft_lora",
    "llm-orpo-lora": "llm_orpo_lora",
    "llm-continued-pretrain": "llm_continued_pretrain",
    "text-classification": "text_classification",
    "token-classification": "token_classification",
    "cross-encoder-rerank": "cross_encoder_rerank",
    "embedding-finetune": "embedding",
    "evaluation-only": "evaluation",
    "asr-whisper-lora": "asr",
    "audio-classification": "audio_classification",
    "vision-classification": "vision_classification",
    "tabular-classification": "tabular_classification",
    # Not training, but takes the same path: embedding generation is a heavy compute job too.
    "rag-index": "rag_index",
    # Export targets. Only those that can REALLY run on the host
    # are listed:
    #   adapter-only / merged-safetensors -> torch + peft is enough (MPS/CPU)
    #   huggingface-hub                   -> upload only, no compute
    # Left out, and why:
    #   vllm-ready -> vLLM validation needs CUDA; it does not run on the host path.
    # A target without a mapping is rejected with a clear error before it runs.
    "export-adapter-only": "export",
    "export-merged-safetensors": "export",
    "export-huggingface-hub": "export",
    # GGUF and Ollama: conversion and quantization are CPU work, and Apple Silicon is a
    # first-class platform for llama.cpp. The only requirement is declaring WHERE
    # llama.cpp is on the host (LLAMA_CPP_DIR / LLAMA_QUANTIZE).
    # If not declared, the export is rejected at creation time and never gets here.
    "export-gguf": "export",
    "export-ollama-modelfile": "export",
    # Packaged archive: file copy, sha256 and zip. No model is
    # loaded and no accelerator is needed - runs anywhere.
    "export-bundle-zip": "export",
    # Development inference session: transformers engine (MPS/CPU).
    "inference-transformers": "inference",
    # GGUF session: serve.py starts llama-server (Metal) on the host.
    "inference-llama.cpp": "inference",
    # Chat with documents: the embedding/reranking engine lives in the indexing directory.
    "inference-pooling": "rag_index",
}


class _ProcessRun:
    def __init__(self, process: asyncio.subprocess.Process, spec: RunSpec) -> None:
        self.process = process
        self.spec = spec
        # `start_new_session=True`: the process leads its own group, and the group
        # id equals the pid. Once the main process has exited and been reaped,
        # `os.getpgid(pid)` no longer works; the group id is kept so leftover child
        # processes (DataLoader workers) can be cleaned up.
        self.pgid = process.pid
        self.cancelled = False
        # Whether the cancel grace period ran out and the process was killed with SIGKILL.
        self.force_killed = False
        self.grace_seconds: int | None = None
        self.outcome: RunOutcome | None = None


def _kill_group(pgid: int, sig: signal.Signals) -> None:
    """Signal the process group. Passes silently if nobody is left in the group."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


EXIT_POLL_SECONDS = 0.1


async def _main_exit(process: asyncio.subprocess.Process, limit: float | None = None) -> int:
    """Waits for the exit code of the MAIN process.

    `asyncio.subprocess.Process.wait()` does not return until the stdout pipe closes,
    even after the process exits. As long as a child that inherited the pipe (a
    DataLoader worker) stays alive, the wait goes on: even if the main process crashed,
    the job looks "running" and cancellation waits for the grace period to run out. The
    exit code is known as soon as the process exits; that is what is checked.
    """
    loop = asyncio.get_running_loop()
    deadline = None if limit is None else loop.time() + limit
    while process.returncode is None:
        if deadline is not None and loop.time() >= deadline:
            raise TimeoutError
        await asyncio.sleep(EXIT_POLL_SECONDS)
    return int(process.returncode)


def outcome_for_exit(run: _ProcessRun, exit_code: int) -> RunOutcome:
    """Maps the exit code to the platform contract; does NOT HIDE a crash.

    Previously EVERY non-zero exit code of a job with a cancel request was mapped to 3
    ("cancelled"). A process that crashed while writing the cancel checkpoint thus also
    showed as "cancelled by the user" (BUG-27).

    Rule:
      - 0 or 3: whatever the process said.
      - Negative (killed by a signal) and cancel requested: we sent the signal
        (SIGTERM before it could be caught, or SIGKILL once the grace period ran out).
        The job is cancelled, but the unclean exit is ALSO recorded.
      - Other positive codes: the process crashed on its own error. Even during
        cancellation this is a crash; the job becomes `failed` and the timing is recorded.
    """
    detail: dict[str, Any] = {"pid": run.process.pid, "raw_exit_code": exit_code}
    if run.cancelled and exit_code < 0:
        detail["forced_kill"] = run.force_killed
        detail["signal"] = -exit_code
        reason = cancel_signal_reason(
            forced=run.force_killed, grace_seconds=run.grace_seconds, signal_number=-exit_code
        )
        cancelled_code, _ = EXIT_CODE_TO_ERROR[EXIT_CANCELLED]
        return RunOutcome(
            exit_code=EXIT_CANCELLED,
            error_code=cancelled_code,
            error_message=CANCEL_SIGNAL_MESSAGE.format(reason=reason),
            detail=detail,
        )
    error_code, message = EXIT_CODE_TO_ERROR.get(exit_code, (None, None))
    if run.cancelled and exit_code not in {EXIT_SUCCESS, EXIT_CANCELLED}:
        detail["during_cancel"] = True
        return RunOutcome(
            exit_code=exit_code,
            error_code=error_code or "runtime",
            error_message=CANCEL_CRASH_MESSAGE.format(code=exit_code),
            detail=detail,
        )
    if exit_code < 0 and message is None:
        # Killed by a signal without a cancel request (e.g. the OS out-of-memory killer).
        message = f"The training process was terminated by signal {-exit_code}."
    return RunOutcome(
        exit_code=exit_code, error_code=error_code, error_message=message, detail=detail
    )


# --- Process registry ----------------------------------------------------------
#
# The job process starts in its own session (`start_new_session=True`): when the worker
# is stopped with Ctrl-C the signal does NOT REACH it and training keeps running unowned.
# Every started process is recorded here; supervision (workers/supervision.py) can find
# a process that has no runner from another worker too, and stop it. Identity is
# verified by pid + start time: the pid may have been reused.

WORKLOAD_DIR_NAME = ".workloads"


def _workload_dir() -> Path:
    return Path(settings.host_workspace_root).resolve() / WORKLOAD_DIR_NAME


def _record_path(pid: int) -> Path:
    return _workload_dir() / f"{pid}.json"


def _process_start(pid: int) -> float | None:
    import psutil

    try:
        process = psutil.Process(pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return None
        return float(process.create_time())
    except psutil.Error:
        return None


def _record_workload(pid: int, spec: RunSpec) -> None:
    directory = _workload_dir()
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "pid": pid,
        "create_time": _process_start(pid),
        "job_id": str(spec.job_id),
        "run_id": str(spec.run_id),
        "template_key": spec.template_key,
        "started_at": datetime.now(UTC).isoformat(),
        "log_file": spec.log_file,
    }
    _record_path(pid).write_text(json.dumps(record), encoding="utf-8")


def _forget_workload(pid: int) -> None:
    with contextlib.suppress(OSError):
        _record_path(pid).unlink()


def _read_records() -> list[dict[str, Any]]:
    directory = _workload_dir()
    if not directory.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in directory.glob("*.json"):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            with contextlib.suppress(OSError):
                path.unlink()
    return records


def _is_same_process(record: dict[str, Any]) -> bool:
    started = _process_start(int(record["pid"]))
    expected = record.get("create_time")
    return started is not None and expected is not None and abs(started - float(expected)) < 1.0


def _pid_of(handle: str) -> int | None:
    prefix = "process-"
    if not handle.startswith(prefix):
        return None
    try:
        return int(handle[len(prefix) :])
    except ValueError:
        return None


class LocalProcessProvider(ComputeProvider):
    """Runs training on the host as a child process (MPS / CPU / CUDA)."""

    kind = "local-process"

    def __init__(self) -> None:
        self._runs: dict[str, _ProcessRun] = {}

    # --- Node info ---------------------------------------------------------

    async def describe_node(self) -> NodeInfo:
        import platform as platform_module

        import psutil

        from app.services.host_metrics import collect_host_metrics

        metrics = await collect_host_metrics()
        gpu = metrics.gpus[0] if metrics.gpus else None
        memory = psutil.virtual_memory()

        return NodeInfo(
            hostname=(
                metrics.hostname or os.environ.get("NODE_HOSTNAME") or platform_module.node()
            ),
            gpu_model=(gpu or {}).get("name") or "CPU",
            gpu_count=1 if gpu else 0,
            vram_total_mb=int((gpu or {}).get("memory_total_mb") or memory.total / (1024 * 1024)),
            cpu_cores=metrics.cpu_logical or psutil.cpu_count(logical=True),
            ram_total_mb=metrics.ram_total_mb or int(memory.total / (1024 * 1024)),
            driver_version=(gpu or {}).get("driver_version"),
            cuda_version=None,
            meta={
                "backend": (gpu or {}).get("backend", "cpu"),
                "unified_memory": bool((gpu or {}).get("unified_memory")),
                "metrics_source": str(metrics.source),
                "platform": metrics.platform,
                # Session admission check (services/inference_capacity.py): transformers
                # sessions reserve no share; fit is judged by MEASURED free memory.
                "memory_available_mb": int(memory.available / (1024 * 1024)),
                "swap_used_mb": int(psutil.swap_memory().used / (1024 * 1024)),
                # A GGUF session (llama.cpp) is offered only if the binary is found.
                "llama_server": llama_server_path(),
            },
        )

    # --- Execution ---------------------------------------------------------

    async def launch(self, spec: RunSpec) -> LaunchResult:
        if _in_container():
            raise RuntimeError(
                "The local-process provider cannot run inside a container. "
                "Start the worker on the host: make worker-host"
            )

        # File system operations are blocking: run in a worker thread.
        command = await asyncio.to_thread(_resolve_entrypoint, spec)
        workspace = await asyncio.to_thread(lambda: Path(spec.workspace_path).resolve())
        await asyncio.to_thread(lambda: workspace.mkdir(parents=True, exist_ok=True))

        # Limited, explicitly listed environment. The host environment is not passed as is.
        environment: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", str(workspace)),
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(_training_root()),
            "WORKSPACE": str(workspace),
            "RUN_ID": str(spec.run_id),
            "JOB_ID": str(spec.job_id),
            "MLFLOW_TRACKING_URI": settings.mlflow_tracking_uri,
            "MLFLOW_RUN_ID": spec.mlflow_run_id or "",
            # Left empty for a run that reports no events: Reporter sends NO request
            # when it sees an empty `api_url` (see Reporter._send).
            "PLATFORM_API_URL": settings.platform_api_url if spec.reports_events else "",
            "PLATFORM_JOB_TOKEN": spec.job_token if spec.reports_events else "",
            # The job runs on the host: straight to MinIO (make worker-host
            # sets S3_ENDPOINT to the host port). The browser address
            # (S3_PUBLIC_ENDPOINT) is the HTTPS proxy with the internal CA under TLS.
            "S3_ENDPOINT": settings.s3_endpoint,
            "S3_BUCKET": settings.s3_bucket_artifacts,
            "S3_BUCKET_DATASETS": settings.s3_bucket_datasets,
            "S3_BUCKET_EXPORTS": settings.s3_bucket_exports,
            "S3_BUCKET_CACHE": settings.s3_bucket_cache,
            "AWS_DEFAULT_REGION": settings.s3_region,
            # HF_HOME is NOT INHERITED from the container path (e.g. /workspace/cache/hf):
            # this provider runs on the host and that path does not exist there;
            # model download would fail with a `mkdir` error.
            #
            # The cache is OUTSIDE the workspace, in a directory shared
            # between runs; otherwise every run would download the same model
            # from scratch.
            "HF_HOME": str(_hf_cache_dir()),
            "TOKENIZERS_PARALLELISM": "false",
            # No code from the Hub while a model loads (training/Dockerfile.base).
            "USE_HUB_KERNELS": "NO",
            # The GGUF export reads these two paths. Passing an empty string is
            # harmless: the script falls back to its default (`/opt/llama.cpp`), and
            # if that is missing too it gives a clear error.
            "LLAMA_CPP_DIR": settings.llama_cpp_dir,
            "LLAMA_QUANTIZE": settings.llama_quantize,
            # Apple Silicon: unsupported operators fall back to the CPU.
            "PYTORCH_ENABLE_MPS_FALLBACK": "1",
            **spec.env,
            # Job-scoped temporary S3 credentials (services/scoped_credentials.py);
            # in `scoped` mode a spec without credentials is rejected; no fallback to root.
            **scoped_credentials.process_environment(spec.s3_credentials),
            # Egress disabled: there is NO WAY to cut the host process's network
            # (macOS, no container). Only Hugging Face is put into offline
            # mode; the preflight reports this as a warning (compute/egress.py).
            **egress.offline_environment(spec.allow_egress),
        }
        # P8: the token goes only to a job that needs it (downloads a gated/private model or
        # publishes to the Hub); the publish token only to the publish job.
        hf_token = await hf_token_for(spec.hf_access)
        if hf_token:
            environment["HF_TOKEN"] = hf_token
        if spec.gpu_required and spec.device_index is not None:
            # Host with more than one CUDA card: the process sees only its own card
            # (services/gpu_devices). The index is NVML (PCI) order; CUDA is put in the same
            # order, its default is "fastest first". MPS does not read these.
            environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            environment["CUDA_VISIBLE_DEVICES"] = str(spec.device_index)
            environment["MTP_GPU_DEVICE_INDEX"] = str(spec.device_index)

        # Long-lived job (inference session): output goes to a file. Once the starting
        # runner returns nobody reads the pipe; a full pipe would block the process.
        log_handle = None
        stdout: Any = asyncio.subprocess.PIPE
        if spec.log_file:
            log_handle = await asyncio.to_thread(open, spec.log_file, "ab")
            stdout = log_handle
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(workspace),
                env=environment,
                stdout=stdout,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,  # in its own process group: clean signals
                limit=STDOUT_LIMIT_BYTES,
            )
        finally:
            # The child process holds its own copy of the file; ours can be closed.
            if log_handle is not None:
                log_handle.close()
        container_id = f"process-{process.pid}"
        self._runs[container_id] = _ProcessRun(process, spec)
        await asyncio.to_thread(_record_workload, process.pid, spec)
        log.info(
            "local_process.launched",
            pid=process.pid,
            template=spec.template_key,
            script=command[-1],
            egress=spec.allow_egress,
            s3_identity="scoped" if spec.s3_credentials is not None else "root",
        )
        return LaunchResult(
            container_id=container_id,
            started=True,
            detail={"pid": process.pid, "command": command},
        )

    async def image_fingerprint(self, image_ref: str) -> dict[str, Any]:
        """This provider uses no image; it runs training in a HOST process.

        The environment's identity is not in an image but in `pip freeze` and library
        versions. The image identity cannot be resolved, and this is recorded
        deliberately - the reproducibility verdict drops below "best effort".
        """
        return {
            "ref": image_ref,
            "resolved": False,
            "reason": "the local-process provider uses no image; training runs in a host process",
        }

    async def stream_logs(self, container_id: str) -> AsyncIterator[str]:
        run = self._runs.get(container_id)
        if run is None or run.process.stdout is None:
            return
        while True:
            try:
                raw = await run.process.stdout.readline()
            except (asyncio.LimitOverrunError, ValueError):
                # Very long line: read it in chunks, do not break the stream.
                raw = await run.process.stdout.read(STDOUT_LIMIT_BYTES)
            if not raw:
                break
            yield terminal_line(raw.decode("utf-8", errors="replace").rstrip("\n"))

    async def wait(self, container_id: str) -> RunOutcome:
        run = self._runs.get(container_id)
        if run is None:
            return RunOutcome(exit_code=1, error_code="runtime", error_message="Process not found.")
        exit_code = await _main_exit(run.process)
        # The main process exited; orphaned child processes (workers) left in the group
        # must not hold memory or the stdout pipe. If the pipe does not close, the log
        # stream does not end either.
        _kill_group(run.pgid, signal.SIGKILL)
        run.outcome = outcome_for_exit(run, exit_code)
        return run.outcome

    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:
        """Cancel: SIGTERM ONLY to the main process; SIGKILL to the group on timeout.

        SIGTERM used to go to the process GROUP. DataLoader workers
        (`dataloader_num_workers > 0`) are in the same group and die from the default
        SIGTERM action; if the main process was writing the cancel checkpoint at that
        moment, it crashed with `RuntimeError: DataLoader worker ... is killed by signal:
        Terminated`. Seen live (2 of 5 cancels): the cancel checkpoint was not written,
        yet the job still showed as "cancelled".

        Workers are the main process's responsibility; the main process shuts them down.
        The group is killed as a whole only if the main process does not exit within the
        grace period; if orphaned child processes remain after the main process exits,
        they are cleaned up too.
        """
        run = self._runs.get(container_id)
        if run is None or run.process.returncode is not None:
            return
        run.cancelled = True
        run.grace_seconds = grace_seconds
        log.info("local_process.sigterm", pid=run.process.pid)
        with contextlib.suppress(ProcessLookupError):
            os.kill(run.process.pid, signal.SIGTERM)
        try:
            await _main_exit(run.process, limit=grace_seconds)
        except TimeoutError:
            log.warning("local_process.grace_expired_killing", pid=run.process.pid)
            run.force_killed = True
        _kill_group(run.pgid, signal.SIGKILL)

    async def cleanup(self, container_id: str) -> None:
        run = self._runs.pop(container_id, None)
        if run is not None:
            # If the main process is still alive, or child processes remain in the group
            # after it exited, they are all killed; no memory is left orphaned.
            _kill_group(run.pgid, signal.SIGKILL)
        pid = _pid_of(container_id)
        if pid is not None:
            await asyncio.to_thread(_forget_workload, pid)

    # --- Supervision ---------------------------------------------------------

    async def list_workloads(self) -> list[Workload]:
        """Registered processes; those whose process is gone return `running=False`."""

        def _collect() -> list[Workload]:
            workloads = []
            for record in _read_records():
                try:
                    started = datetime.fromisoformat(str(record.get("started_at")))
                except ValueError:
                    started = None
                workloads.append(
                    Workload(
                        handle=f"process-{record['pid']}",
                        job_id=record.get("job_id"),
                        run_id=record.get("run_id"),
                        template_key=record.get("template_key"),
                        running=_is_same_process(record),
                        started_at=started,
                    )
                )
            return workloads

        return await asyncio.to_thread(_collect)

    async def tail_logs(self, handle: str, *, lines: int = 200) -> str:
        """Tail of the output written to a file (inference session; `RunSpec.log_file`)."""
        pid = _pid_of(handle)
        if pid is None:
            return ""

        def _read() -> str:
            record = next((r for r in _read_records() if r.get("pid") == pid), None)
            path = Path(str(record.get("log_file") or "")) if record else None
            if path is None or not path.is_file():
                return ""
            with path.open("rb") as handle_:
                handle_.seek(0, os.SEEK_END)
                size = handle_.tell()
                handle_.seek(max(0, size - 256 * 1024))
                text = handle_.read().decode("utf-8", "replace")
            return "\n".join(terminal_line(line) for line in text.splitlines()[-lines:])

        return await asyncio.to_thread(_read)

    async def terminate(self, handle: str, *, grace_seconds: int) -> None:
        """Also stops a process this worker did not start (a previous or another worker):
        SIGTERM first (cancel checkpoint), then SIGKILL to the group on timeout."""
        if handle in self._runs:
            await self.cancel(handle, grace_seconds=grace_seconds)
            await self.cleanup(handle)
            return
        pid = _pid_of(handle)
        if pid is None:
            return
        record = next((r for r in await asyncio.to_thread(_read_records) if r["pid"] == pid), None)
        if record is not None and await asyncio.to_thread(_is_same_process, record):
            log.warning("local_process.terminate", pid=pid, grace=grace_seconds)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGTERM)
            # Child of another process: cannot be `wait`ed on, so it is polled.
            for _ in range(max(1, grace_seconds * 2)):
                if not await asyncio.to_thread(_is_same_process, record):
                    break
                await asyncio.sleep(0.5)
            # Identity was just verified: the group is still this job's group.
            _kill_group(pid, signal.SIGKILL)
        await asyncio.to_thread(_forget_workload, pid)

    # --- Telemetry ---------------------------------------------------------

    def _training_footprint_mb(self) -> int | None:
        """Total resident memory (MB) of the running training processes.

        Machines with unified memory (Apple Silicon) have no separate VRAM counter:
        the host agent reports the RAM used by the WHOLE system as "GPU memory".
        Recording that as the run's peak VRAM is misleading - a run planned with an
        8 GB budget would look like it used 36 GB.

        Instead, the footprint of the training process tree is measured: MPS buffer
        memory is included in this footprint, so the measurement gives the share the
        run really holds.
        """
        import psutil

        total = 0
        found = False
        for run in self._runs.values():
            if run.process.returncode is not None:
                continue
            try:
                proc = psutil.Process(run.process.pid)
                total += proc.memory_info().rss
                for child in proc.children(recursive=True):
                    with contextlib.suppress(psutil.Error):
                        total += child.memory_info().rss
                found = True
            except psutil.Error:
                continue
        return int(total / (1024 * 1024)) if found else None

    async def sample_gpu(self, device_index: int | None = None) -> GpuSample | None:
        """REAL measurement; returns None when there is no data (no made-up values)."""
        from app.services.host_metrics import collect_host_metrics

        metrics = await collect_host_metrics()
        if not metrics.gpus:
            return None
        index = device_index or 0
        if index >= len(metrics.gpus):
            return None
        gpu = metrics.gpus[index]
        total = int(gpu.get("memory_total_mb") or 0)
        used = gpu.get("memory_used_mb")
        if bool(gpu.get("unified_memory")):
            used = await asyncio.to_thread(self._training_footprint_mb)
        if total <= 0 or used is None:
            return None
        # macOS does not report GPU utilization without privileges; in that case the
        # percent FIELD is left EMPTY, not written as zero.
        utilization = gpu.get("utilization_percent")
        return GpuSample(
            vram_used_mb=int(used),
            vram_total_mb=total,
            utilization_percent=None if utilization is None else float(utilization),
            temperature_c=gpu.get("temperature_c"),
            power_watts=gpu.get("power_watts"),
            throttling=bool(gpu.get("throttling")),
            memory_source="process_rss" if bool(gpu.get("unified_memory")) else None,
        )
