"""Olay bildirmeyen kosular (B12).

RAG gomme/yeniden siralama isleri konteynerde calisir ama arkalarinda
bir `TrainingRun` YOKTUR. Yine de konteynere olay ucu veriliyordu ve
Reporter her olay grubu icin sunu basiyordu:

    [reporter] olay reddedildi: 404 · Run bulunamadi

Yanlis olan ucun reddetmesi degildi - yanlis olan, kullanamayacagi bir
ucu konteynere vermekti. Gercek hatalar bu gurultunun icinde kayboldu:
reranker'in HIC calismadigi (B7) bu yuzden gec fark edildi.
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
    """Egitim kosulari bildirmeye devam etmeli; istisna RAG tarafi."""
    assert _spec(reports_events=True).reports_events is True
    assert RunSpec.__dataclass_fields__["reports_events"].default is True


def _env_assignments(module_path: str) -> dict[str, str]:
    """Saglayicinin `launch` govdesindeki ortam sozlugu, kaynak halinde."""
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
    raise AssertionError(f"{module_path}: ortam sozlugu bulunamadi")


def test_both_providers_honour_the_flag() -> None:
    """IKI saglayici da. Tek birini duzeltmek bu projede yetmedi.

    Ayni sozlesmeyi iki yerde tutmanin bedeli tekrar tekrar goruldu:
    biri guncellenir, digeri unutulur ve fark yalnizca o saglayiciyla
    kosuldugunda ortaya cikar.
    """
    import app.compute.local_docker as docker_provider
    import app.compute.local_process as process_provider

    for module in (docker_provider, process_provider):
        env = _env_assignments(inspect.getfile(module))
        for key in ("PLATFORM_API_URL", "PLATFORM_JOB_TOKEN"):
            assert key in env, f"{module.__name__}: {key} yok"
            assert "spec.reports_events" in env[key], (
                f"{module.__name__}: {key} bayragi okumuyor - olay bildirmeyen "
                "kosu yine 404 uretir"
            )


def test_the_reporter_stays_silent_without_an_api_url() -> None:
    """Sozlesmenin karsi ucu: bos `api_url` istek ATMAMALI.

    Bayrak yalnizca ortam degiskenini bosaltir; sessizligi saglayan sey
    Reporter'in bu kontrolu. Ikisi birlikte dogru.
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
    """Yalnizca hata halinde saklamak uyarilari gorunmez kilardi.

    Reranker yuklenemeyip sessizce atlanirsa kosu "basarili" biter ve
    tek iz konteyner ciktisinda kalir.
    """
    from app.workers import rag_runner

    body = inspect.getsource(rag_runner._run_rag_container)
    assert 'meta["container_log"] = tail_of(log_lines)' in body

    for model in ("RagIndex", "RagEvaluation"):
        module = __import__("app.models.rag", fromlist=[model])
        assert hasattr(getattr(module, model), "container_log"), f"{model}.container_log yok"


def test_the_tail_is_bounded() -> None:
    """Sinirsiz log tutmak veritabanini sisirir; sinir yazili olmali."""
    from app.workers.rag_runner import CONTAINER_LOG_CHARS, CONTAINER_LOG_LINES, tail_of

    huge = [f"satir {i} " + "x" * 500 for i in range(1000)]
    result = tail_of(huge)
    assert len(result) <= CONTAINER_LOG_CHARS
    assert CONTAINER_LOG_LINES == 60
    assert result.endswith("x")


def test_a_failed_container_carries_its_output_with_the_error() -> None:
    """Hata mesaji 4000 karaktere kirpilirken once cikti gidiyordu."""
    from app.workers.rag_runner import ContainerFailure

    error = ContainerFailure("konteyner dustu", container_log="Traceback ...")
    assert error.container_log == "Traceback ..."
    assert isinstance(error, RuntimeError)
