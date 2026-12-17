"""Canlilik ile telemetri ayri olgulardir (B22).

Canli yasandi (bu duzeltmeleri dogrularken): `audio-classification`
kosusunun hazirligi 103 saniye surdu (48 ses dosyasinin indirilmesi ve
taban modelin ilk kez cekilmesi). O pencerede hicbir sey kalp atisini
yenilemedi; supurucu isi `orphaned` isaretledi.

Ardindan kosturucu `preparing -> running` gecisini denedi ve
`InvalidStateTransition` ile oldu. Konteyner SAHIPSIZ kosmaya devam
etti: hicbir sey onu sonlandirmayacak, GPU rezervasyonunu hicbir sey
birakmayacakti.

Kok neden: kalp atisi guncellemesi `if sample is not None` blogunun
ICINDEYDI. NVML'in olmadigi her makinede (macOS/MPS, CPU-only node)
hicbir ornek gelmez - ve 90 saniyeden uzun suren her kosu saglikliyken
"olu" ilan edilir.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from app.models.enums import JobStatus
from app.services.job_state import can_transition


def _runner_function(name: str) -> ast.FunctionDef:
    source = (Path(__file__).resolve().parents[1] / "app" / "workers" / "runner.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef) and node.name == name
    )


def test_the_heartbeat_does_not_depend_on_gpu_telemetry() -> None:
    """Kalp atisi `if sample is not None` blogunun DISINDA olmali.

    Bu testin sekli kasitli: davranisi degil, KODUN YAPISINI sabitler.
    Cunku hatanin kendisi bir yapi hatasiydi - dogru cagri, yanlis
    yerde duruyordu.
    """
    node = _runner_function("_pump_telemetry")
    loop = next(n for n in ast.walk(node) if isinstance(n, ast.While))

    # DIKKAT: `ast.unparse(stmt)` bir `if` ifadesini GOVDESIYLE BIRLIKTE
    # dizeye cevirir. Dizede arama yapmak, cagri `if` icine geri
    # tasinsa bile eslesir - yani test her iki halde de gecerdi. Ilk
    # yazdigim hali tam olarak boyleydi ve mutasyon testinde yakalanmadi.
    # Bu yuzden ifadenin KENDISINE bakilir.
    def is_heartbeat_call(stmt: ast.stmt) -> bool:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Await):
            return False
        call = stmt.value.value
        return isinstance(call, ast.Call) and getattr(call.func, "id", "") == "_touch_heartbeat"

    assert any(is_heartbeat_call(stmt) for stmt in loop.body), (
        "kalp atisi dongunun DOGRUDAN govdesinde degil; telemetriye bagli kalmis"
    )


def test_preparation_also_beats() -> None:
    """`_pump_telemetry` ancak konteyner BASLADIKTAN sonra kurulur.

    Ondan once veri seti indirilir ve konteyner icinde taban model
    cekilir; ilk indirmede bu pencere dakikalari bulur.
    """
    source = inspect.getsource(__import__("app.workers.runner", fromlist=["_execute"])._execute)
    assert "_beat_while_preparing" in source
    assert source.index("_beat_while_preparing") < source.index("_prepare_workspace(workspace")


def test_the_heartbeat_invents_no_metrics() -> None:
    """Kalp atisi bir OLCUM degildir; sahte GPU degeri uretmemeli."""
    node = _runner_function("_touch_heartbeat")
    body = "\n".join(ast.unparse(stmt) for stmt in node.body)
    assert "last_heartbeat_at" in body
    for forbidden in ("vram_used_mb", "utilization", "ingest_event", "temperature"):
        assert forbidden not in body, f"kalp atisi telemetri uretiyor: {forbidden}"


def test_a_live_runner_can_reclaim_a_wrongly_orphaned_job() -> None:
    """Supurucunun karari bir TAHMIN, kosturucunun varligi KANITTIR."""
    assert can_transition(JobStatus.ORPHANED, JobStatus.RUNNING)
    assert can_transition(JobStatus.ORPHANED, JobStatus.PREPARING)


def test_reclaiming_is_recorded_not_silent() -> None:
    """Supurucunun yanildigi gorunur kalmali."""
    runner = __import__("app.workers.runner", fromlist=["_reclaim_if_orphaned"])
    source = inspect.getsource(runner._reclaim_if_orphaned)
    assert "reclaimed_from_orphaned" in source
    # Yanlis teshisin kalintisi da temizlenmeli: is tamamlandiginda
    # "Worker heartbeat'i kesildi" mesaji ekranda kalmamali.
    assert "job.error_message = None" in source
    assert "job.finished_at = None" in source
    # Geri alma yalnizca baslangicta degil: kalp atisinda ve hukum yazilirken
    # de yapilir (S15: `ORPHANED -> COMPLETED` yasak oldugu icin hukum
    # yazilamiyordu).
    # Konteyner basladiktan sonraki adimlar gozetim altinda `_run_launched`'dadir.
    for name in ("_run_launched", "_touch_heartbeat", "_record_outcome"):
        assert "_reclaim_if_orphaned(" in inspect.getsource(getattr(runner, name)), name


def test_a_completed_job_can_never_be_reclaimed() -> None:
    """Geri alma yalnizca yanlis teshis icindir, gecmisi degistirmek icin degil."""
    for target in (JobStatus.RUNNING, JobStatus.PREPARING, JobStatus.QUEUED):
        assert not can_transition(JobStatus.COMPLETED, target)
