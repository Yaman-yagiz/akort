"""Runs that do not report events (B12).

RAG embedding/reranking jobs run in a container but have NO `TrainingRun`
behind them. The container was still given the event endpoint and the Reporter
printed this for every event batch:

    [reporter] olay reddedildi: 404 · Run bulunamadi

The endpoint rejecting was not the problem - the problem was giving the
container an endpoint it could not use. Real errors got lost in this noise:
that is why it was noticed late that the reranker NEVER ran (B7).
"""

from __future__ import annotations

import ast
import inspect
import tempfile
import uuid
from pathlib import Path

from app.compute.base import RunSpec


def _spec(*, reports_events: bool) -> RunSpec:
    return RunSpec(
        job_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        template_key="rag-index",
        image_ref="akort/rag-index:1",
        entrypoint="python -u /app/embed.py",
        config={},
        workspace_path=str(Path(tempfile.gettempdir()) / "ws"),
        job_token="token-123",
        reports_events=reports_events,
    )


def test_reporting_is_the_default() -> None:
    """Training runs must keep reporting; the exception is the RAG side."""
    assert _spec(reports_events=True).reports_events is True
    assert RunSpec.__dataclass_fields__["reports_events"].default is True


def _env_assignments(module_path: str) -> dict[str, str]:
    """The environment dict in the provider's `launch` body, as source."""
    source = Path(module_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            target = node.targets[0]
            name = getattr(target, "id", None)
            if name in {"environment", "environment: dict[str, str]"} and isinstance(
                node.value, ast.Dict
            ):
                return {
                    ast.literal_eval(key): ast.unparse(value)
                    for key, value in zip(node.value.keys, node.value.values, strict=False)
                    if isinstance(key, ast.Constant)
                }
        if (
            isinstance(node, ast.AnnAssign)
            and getattr(node.target, "id", "") == "environment"
            and isinstance(node.value, ast.Dict)
        ):
            return {
                ast.literal_eval(key): ast.unparse(value)
                for key, value in zip(node.value.keys, node.value.values, strict=False)
                if isinstance(key, ast.Constant)
            }
    raise AssertionError(f"{module_path}: environment dict not found")


def test_both_providers_honour_the_flag() -> None:
    """BOTH providers. Fixing only one was not enough in this project.

    The cost of keeping the same contract in two places was seen again and again:
    one is updated, the other is forgotten, and the difference only shows up when
    that provider is run.
    """
    import app.compute.local_docker as docker_provider
    import app.compute.local_process as process_provider

    for module in (docker_provider, process_provider):
        env = _env_assignments(inspect.getfile(module))
        for key in ("PLATFORM_API_URL", "PLATFORM_JOB_TOKEN"):
            assert key in env, f"{module.__name__}: {key} missing"
            assert "spec.reports_events" in env[key], (
                f"{module.__name__}: does not read the {key} flag - a run without events produces 404 again"
            )


def test_the_reporter_stays_silent_without_an_api_url() -> None:
    """The other end of the contract: an empty `api_url` must NOT send requests.

    The flag only empties the environment variable; what keeps it silent is this
    check in the Reporter. Together the two are correct.
    """
    source = (
        Path(__file__).resolve().parents[2].joinpath("training/common/reporter.py")
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    send = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_send"
    )
    first = ast.unparse(send.body[0])
    assert "not self.config.api_url" in first
    assert "return" in first


def test_rag_runs_do_not_report_events() -> None:
    from app.workers import rag_runner

    body = inspect.getsource(rag_runner._run_rag_container)
    assert "reports_events=False" in body


def test_the_container_output_is_kept_on_success_too() -> None:
    """Keeping it only on failure would hide the warnings.

    If the reranker fails to load and is silently skipped, the run ends as
    "successful" and the only trace is left in the container output.
    """
    from app.workers import rag_runner

    body = inspect.getsource(rag_runner._run_rag_container)
    assert 'meta["container_log"] = tail_of(log_lines)' in body

    for model in ("RagIndex", "RagEvaluation"):
        module = __import__("app.models.rag", fromlist=[model])
        assert hasattr(getattr(module, model), "container_log"), f"{model}.container_log missing"


def test_the_tail_is_bounded() -> None:
    """Keeping unlimited logs bloats the database; the limit must be written down."""
    from app.workers.rag_runner import CONTAINER_LOG_CHARS, CONTAINER_LOG_LINES, tail_of

    huge = [f"satir {i} " + "x" * 500 for i in range(1000)]
    result = tail_of(huge)
    assert len(result) <= CONTAINER_LOG_CHARS
    assert CONTAINER_LOG_LINES == 60
    assert result.endswith("x")


def test_a_failed_container_carries_its_output_with_the_error() -> None:
    """When the error message was cut to 4000 characters, the output went first."""
    from app.workers.rag_runner import ContainerFailure

    error = ContainerFailure("container crashed", container_log="Traceback ...")
    assert error.container_log == "Traceback ..."
    assert isinstance(error, RuntimeError)
