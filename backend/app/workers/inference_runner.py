"""Cikarim oturumu: motoru baslatir, hazir olmasini bekler, canli tutar, durdurur.

Yasam dongusu (services/inference.py):

  queued -> starting -> ready -> stopping -> stopped
                 \\-> failed (baslatilamadi / hazir olmadi / calisirken kapandi)

- `start_inference_session` (GPU kuyrugu): motoru baslatir ve saglik ucu
  cevap verene kadar bekler. Bu sirada isin kirasini kendisi tutar; hazir
  olunca kirayi `keep_inference_sessions`'a DEVREDER ve doner. Oturum GPU
  seridini kilitlemez; bellegin payini tutar (`memory_fraction`).
- `keep_inference_sessions` (CPU worker, 30 sn): hazir oturumlarin kirasini
  yeniler, suresi dolani ya da durdurulmasi isteneni durdurur, kapanmis
  motoru `failed` yapar ve log kuyrugunu gunceller. Bu cron yoksa (CPU worker
  coktu) kira duser ve sahipsiz is temizleyicisi motoru durdurur.
- `stop_inference_session` (CPU kuyrugu): kullanici durdurdugunda hemen.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import socket
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select

from app.compute import get_provider
from app.compute.base import ComputeProvider, RunSpec, Workload
from app.core.config import settings
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.inference import InferenceSession
from app.schemas.inference import SessionConfig
from app.services import hf_access, inference_engines, scoped_credentials
from app.services import inference as service
from app.workers import supervision

log = get_logger(__name__)

ENTRYPOINT = "python -u /app/inference/serve.py"
# Gomme/yeniden siralama: rag-index imajinda (indeksle ayni kutuphane).
POOLING_ENTRYPOINT = "python -u /app/serve_pooling.py"
POOLING_IMAGE = "akort/rag-index:1"
HEALTH_POLL_SECONDS = 3.0
LOG_REFRESH_POLLS = 5
LOG_TAIL_LINES = 200
STOP_GRACE_SECONDS = 20
# Hata ozeti ile motor ciktisini ayiran isaret (services/failure_text.OUTPUT_MARKERS).
OUTPUT_MARKER = "\n\n--- son cikti ---\n"

# Kaydedilen ozet cumleleri (services/failure_text'te tanimli; arayuz iki dilde).
LAUNCH_FAILED = "Cikarim motoru baslatilamadi: "
STARTUP_TIMEOUT = "Cikarim motoru {seconds} sn icinde hazir olmadi; durduruldu."
EXITED = "Cikarim motoru hazir olmadan kapandi. Ayrinti icin motorun ciktisina bakin."
CRASHED = "Cikarim motoru calisirken kapandi. Ayrinti icin motorun ciktisina bakin."

STOP_USER = "user"
STOP_EXPIRED = "ttl_expired"


class _StartFailed(Exception):
    """Motor hazir olmadi; kayit kapatildi, konteyner durduruldu."""


def _free_port() -> int:
    """Host'ta bos bir port (local-process). Yalnizca 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def workspace_for(session_id: uuid.UUID | str) -> Path:
    return Path(settings.host_workspace_root) / f"inference-{session_id}"


def _with_output(message: str, tail: str) -> str:
    tail = tail.strip()
    return f"{message}{OUTPUT_MARKER}{tail[-6000:]}" if tail else message


async def _workload(provider: ComputeProvider, handle: str | None) -> Workload | bool | None:
    """Motorun is kaydi; yoksa None. Saglayiciya ulasilamiyorsa True (karar verilmez)."""
    if not handle:
        return None
    try:
        workloads = await provider.list_workloads()
    except Exception as exc:  # saglayiciya ulasilamiyorsa karar verilmez
        log.warning("inference.list_failed", error=str(exc))
        return True
    return next((w for w in workloads if w.handle == handle), None)


async def _alive(provider: ComputeProvider, handle: str | None) -> bool:
    found = await _workload(provider, handle)
    if found is True:
        return True
    return isinstance(found, Workload) and found.running


async def _child_oom(provider: ComputeProvider, handle: str | None) -> str | None:
    """Konteyner ayaktayken bir sureci cgroup sinirinda olduruldu mu; oyleyse cumle.

    Motorun yardimci sureci (TensorRT-LLM'in MPI iscisi) olunce ana surec
    ayakta kalir ve saglik ucu hic cevap vermez; beklemek yalnizca baslatma
    suresini doldurur.
    """
    from app.compute.base import HOST_OOM_LIMIT_MESSAGE, HOST_OOM_MESSAGE

    found = await _workload(provider, handle)
    if not isinstance(found, Workload) or not found.running or not found.oom_killed:
        return None
    if found.memory_limit_mb:
        return HOST_OOM_LIMIT_MESSAGE.format(limit_mb=found.memory_limit_mb)
    return HOST_OOM_MESSAGE


async def _host_oom_message(provider: ComputeProvider, handle: str) -> str | None:
    """Duran konteyner OOMKilled ise kaydedilecek cumle; degilse ya da okunamazsa None."""
    from app.compute.base import host_oom_message

    try:
        async with asyncio.timeout(10):
            outcome = await provider.wait(handle)
    except Exception as exc:  # okunamadi: genel "kapandi" cumlesi kalir
        log.warning("inference.exit_state_failed", error=str(exc)[:200])
        return None
    return host_oom_message(outcome)


async def _healthy(client: httpx.AsyncClient, base_url: str) -> bool:
    try:
        response = await client.get(f"{base_url}/health")
    except httpx.HTTPError:
        return False
    return response.status_code == 200


async def _update(session_id: uuid.UUID, **fields: Any) -> None:
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        if record is None:
            return
        for key, value in fields.items():
            setattr(record, key, value)


async def _fail(session_id: uuid.UUID, code: str, message: str, *, tail: str = "") -> None:
    await _update(
        session_id,
        status=service.FAILED,
        error_code=code,
        error_message=message,
        log_tail=tail[-20000:] or None,
        stopped_at=utcnow(),
    )


async def _credentials(
    provider: ComputeProvider, session_id: uuid.UUID, source: dict[str, Any]
) -> Any:
    if not scoped_credentials.wanted(getattr(provider, "kind", None)):
        return None
    merged = merged_weights(source)
    checkpoint = None
    if source.get("checkpoint_prefix") and merged is None:
        checkpoint = scoped_credentials.CheckpointRef(
            str(source["checkpoint_prefix"]), str(source.get("checkpoint_run_id") or "")
        )
    return await scoped_credentials.issue(
        scoped_credentials.inference_scope(
            session_id, checkpoint=checkpoint, merged_prefix=merged[0] if merged else None
        )
    )


def merged_weights(source: dict[str, Any]) -> tuple[str, str] | None:
    """Birlestirilmis disa aktarimdan sunuluyorsa (onek, kova); degilse None."""
    if source.get("weights") != "merged" or not source.get("merged_prefix"):
        return None
    bucket = source.get("merged_bucket") or settings.s3_bucket_exports
    return str(source["merged_prefix"]), str(bucket)


# --- Baslatma ----------------------------------------------------------------------


async def start_inference_session(ctx: dict[str, Any], session_id: str) -> dict[str, Any]:
    supervision.start_clock(ctx)
    session_uuid = uuid.UUID(session_id)
    provider = get_provider()

    async with session_scope() as session:
        record = await session.get(InferenceSession, session_uuid)
        if record is None:
            return {"status": "missing"}
        if record.status != service.QUEUED:
            return {"status": "skipped", "reason": record.status}
        if record.stop_requested_at is not None:
            record.status = service.STOPPED
            record.error_code = STOP_USER
            record.stopped_at = utcnow()
            return {"status": "stopped_before_start"}
        record.status = service.STARTING
        record.started_at = utcnow()
        local = record.provider_kind == "local-process"
        record.endpoint_port = _free_port() if local else service.CONTAINER_PORT
        engine = record.engine
        # Oturumun karti (services/gpu_devices); konteyner yalnizca onu gorur.
        device_index = record.device_index
        source = dict(record.source_json or {})
        config = SessionConfig.model_validate(record.config_json or {})
        merged = merged_weights(source)
        decision = dict(source.get("engine_decision") or {})
        payload = {
            "session_id": session_id,
            "engine": engine,
            "served_model_name": record.served_model_name,
            "base_model_ref": source.get("base_model_ref"),
            # Indirilecek agirlik: birlestirilmis disa aktarimin dizini (tam
            # model, LoRA yok) ya da versiyonun checkpoint'i.
            "checkpoint_prefix": merged[0] if merged else source.get("checkpoint_prefix"),
            "weights_bucket": merged[1] if merged else settings.s3_bucket_artifacts,
            # Host'taki motor yalnizca bu makineye; konteynerdeki motor kendi
            # agina (yayinlanmis port YOK).
            "host": "127.0.0.1" if local else "0.0.0.0",
            "port": record.endpoint_port,
            "max_model_len": config.max_model_len,
            "dtype": config.dtype,
            "trust_remote_code": config.trust_remote_code,
            "vllm_args": service.vllm_args(config) if engine == inference_engines.VLLM else [],
            # Birlesik bellekte vLLM'in KV onbellegi (bayt); konteyner olcum yapmaz.
            "kv_cache_bytes": decision.get("kv_cache_bytes")
            if engine == inference_engines.VLLM
            else None,
            # TensorRT-LLM: komut satiri bayraklari ve LLM API ayarlari (YAML).
            **(
                {
                    "host_memory_min_mb": inference_engines.trtllm_host_mb(source, config),
                    "trtllm_args": service.trtllm_args(config),
                    "trtllm_options": service.trtllm_options(
                        config, kv_cache_max_tokens=decision.get("kv_cache_max_tokens")
                    ),
                }
                if engine == inference_engines.TRTLLM
                else {}
            ),
            "pooling_mode": source.get("pooling_mode"),
            "artifact_bucket": settings.s3_bucket_artifacts,
            # llama.cpp (GGUF): `llama-server` bayraklari; host'ta ikilinin yolu.
            **(
                {
                    "llamacpp_args": service.llamacpp_args(config),
                    "llama_server_bin": settings.llama_server_bin if local else "",
                }
                if engine == inference_engines.LLAMACPP
                else {}
            ),
        }

    workspace = workspace_for(session_uuid)
    await asyncio.to_thread(workspace.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(
        (workspace / "config.json").write_text, json.dumps(payload, indent=2), "utf-8"
    )
    try:
        credentials = await _credentials(provider, session_uuid, source)
    except scoped_credentials.ScopedCredentialsError as exc:
        await _fail(session_uuid, "infrastructure", str(exc)[:2000])
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        return {"status": "failed", "stage": "credentials"}

    spec = RunSpec(
        job_id=session_uuid,
        run_id=session_uuid,
        template_key=f"inference-{engine}",
        image_ref=POOLING_IMAGE
        if engine == service.POOLING_ENGINE
        else inference_engines.engine_image(engine),
        entrypoint=POOLING_ENTRYPOINT if engine == service.POOLING_ENGINE else ENTRYPOINT,
        config=payload,
        workspace_path=str(workspace),
        job_token="",
        reports_events=False,
        # Gomme modeli GPU'da hizlidir (NVIDIA); Mac'te host sureci MPS'i kullanir.
        gpu_required=engine
        in {
            *inference_engines.GENERATION_ENGINES,
            service.POOLING_ENGINE,
            inference_engines.LLAMACPP,
        },
        allow_egress=settings.allow_training_egress,
        # P8: oturumun taban modeli kapali/ozel bir depodaysa indirme token'i.
        # Birlestirilmis model platformun deposundan iner; Hub'a gerek yok.
        hf_access=await hf_access.for_refs([] if merged else [source.get("base_model_ref")]),
        s3_credentials=credentials,
        log_file=str(workspace / "engine.log") if payload["host"] == "127.0.0.1" else None,
        device_index=device_index,
    )
    try:
        launch = await provider.launch(spec)
    except Exception as exc:
        log.exception("inference.launch_failed", session=session_id, error=str(exc))
        await _fail(session_uuid, "launch_failed", f"{LAUNCH_FAILED}{exc}"[:2000])
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        return {"status": "failed", "stage": "launch"}
    await _update(session_uuid, container_id=launch.container_id)

    started = time.monotonic()
    try:
        # Kira bu gorev surdukce burada; hazir olunca cron'a devredilir.
        async with supervision.supervise(
            provider,
            launch.container_id,
            on_interrupt=supervision.record_closer(spec, launch.container_id),
            handover=True,
            expected=(_StartFailed,),
        ):
            result = await _wait_until_ready(provider, session_uuid, launch.container_id)
    except _StartFailed as exc:
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        return {"status": "failed", "reason": str(exc)}

    tail = await provider.tail_logs(launch.container_id, lines=LOG_TAIL_LINES)
    if result == "stop":
        await provider.terminate(launch.container_id, grace_seconds=STOP_GRACE_SECONDS)
        await supervision.release_lease(launch.container_id)
        await _update(
            session_uuid,
            status=service.STOPPED,
            error_code=STOP_USER,
            stopped_at=utcnow(),
            log_tail=tail or None,
        )
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        return {"status": "stopped"}

    async with session_scope() as session:
        record = await session.get(InferenceSession, session_uuid)
        if record is not None:
            record.status = service.READY
            record.ready_at = utcnow()
            record.expires_at = service.expires_after_ready(record)
            record.load_seconds = round(time.monotonic() - started, 1)
            record.log_tail = tail or None
    log.info("inference.ready", session=session_id, seconds=round(time.monotonic() - started, 1))
    return {"status": "ready"}


async def _wait_until_ready(provider: ComputeProvider, session_uuid: uuid.UUID, handle: str) -> str:
    """'ready' ya da 'stop'. Hazir olmazsa kaydi kapatir ve `_StartFailed`."""
    deadline = time.monotonic() + settings.inference_startup_timeout_seconds
    polls = 0
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_uuid)
        base_url = service.job_base_url(record) if record is not None else ""
    async with httpx.AsyncClient(timeout=5.0) as client:
        while True:
            if await _healthy(client, base_url):
                return "ready"
            async with session_scope() as session:
                record = await session.get(InferenceSession, session_uuid)
                if record is None or record.stop_requested_at is not None:
                    return "stop"
            child_oom = await _child_oom(provider, handle)
            if child_oom is not None:
                tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES)
                await provider.terminate(handle, grace_seconds=0)
                await _fail(session_uuid, "host_oom", _with_output(child_oom, tail), tail=tail)
                raise _StartFailed("host_oom")
            if not await _alive(provider, handle):
                tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES)
                # Konteyner host RAM sinirinda olduruldu mu (OOMKilled): cikti
                # bunu soylemez, yalnizca kesilir.
                host_oom = await _host_oom_message(provider, handle)
                await provider.terminate(handle, grace_seconds=0)
                if host_oom is not None:
                    await _fail(session_uuid, "host_oom", _with_output(host_oom, tail), tail=tail)
                    raise _StartFailed("host_oom")
                await _fail(session_uuid, "exited", _with_output(EXITED, tail), tail=tail)
                raise _StartFailed("exited")
            if time.monotonic() > deadline:
                tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES)
                await provider.terminate(handle, grace_seconds=STOP_GRACE_SECONDS)
                seconds = settings.inference_startup_timeout_seconds
                await _fail(
                    session_uuid,
                    "startup_timeout",
                    _with_output(STARTUP_TIMEOUT.format(seconds=seconds), tail),
                    tail=tail,
                )
                raise _StartFailed("timeout")
            polls += 1
            if polls % LOG_REFRESH_POLLS == 0:
                # Yukleme dakikalar surebilir: arayuz ilerlemeyi loglardan gorur.
                tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES)
                await _update(session_uuid, log_tail=tail or None)
            await asyncio.sleep(HEALTH_POLL_SECONDS)


# --- Durdurma ve canli tutma ---------------------------------------------------------


async def _stop(provider: ComputeProvider, session_uuid: uuid.UUID, reason: str) -> bool:
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_uuid)
        if record is None or record.status in service.TERMINAL:
            return False
        if record.status == service.QUEUED:
            record.status = service.STOPPED
            record.error_code = reason
            record.stopped_at = utcnow()
            return True
        if record.status == service.STARTING:
            # Baslatan gorev istegi gorur ve motoru kendisi durdurur.
            return False
        record.status = service.STOPPING
        handle = record.container_id
    tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES) if handle else ""
    if handle:
        await provider.terminate(handle, grace_seconds=STOP_GRACE_SECONDS)
        await supervision.release_lease(handle)
    await _update(
        session_uuid,
        status=service.STOPPED,
        error_code=reason,
        stopped_at=utcnow(),
        log_tail=tail or None,
    )
    await asyncio.to_thread(shutil.rmtree, workspace_for(session_uuid), True)
    log.info("inference.stopped", session=str(session_uuid), reason=reason)
    return True


async def stop_inference_session(ctx: dict[str, Any], session_id: str) -> dict[str, Any]:
    stopped = await _stop(get_provider(), uuid.UUID(session_id), STOP_USER)
    return {"stopped": stopped}


async def keep_inference_sessions(ctx: dict[str, Any]) -> dict[str, int]:
    """Hazir oturumlarin kirasini yeniler; suresi doldu/durduruldu/kapandi ise kapatir."""
    provider = get_provider()
    async with session_scope() as session:
        rows = list(
            (
                await session.execute(
                    select(InferenceSession).where(
                        InferenceSession.status.in_([service.READY, service.STOPPING])
                    )
                )
            ).scalars()
        )
        sessions = [
            (r.id, r.container_id, r.status, r.stop_requested_at, r.expires_at) for r in rows
        ]
    kept = stopped = failed = 0
    now = utcnow()
    for session_id, handle, status, stop_requested, expires in sessions:
        if status == service.STOPPING or stop_requested is not None:
            stopped += int(await _stop(provider, session_id, STOP_USER))
            continue
        if expires is not None and now >= expires:
            stopped += int(await _stop(provider, session_id, STOP_EXPIRED))
            continue
        tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES) if handle else ""
        child_oom = await _child_oom(provider, handle)
        if child_oom is not None and handle:
            # Calisirken bir sureci olduruldu: motor yarim kalmis olabilir.
            with contextlib.suppress(Exception):
                await provider.terminate(handle, grace_seconds=0)
                await supervision.release_lease(handle)
            await _fail(session_id, "host_oom", _with_output(child_oom, tail), tail=tail)
            failed += 1
            continue
        if not await _alive(provider, handle):
            with contextlib.suppress(Exception):
                if handle:
                    await provider.terminate(handle, grace_seconds=0)
                    await supervision.release_lease(handle)
            await _fail(session_id, "crashed", _with_output(CRASHED, tail), tail=tail)
            failed += 1
            continue
        if handle:
            await supervision.set_lease(handle)
        await _update(session_id, log_tail=tail or None)
        kept += 1
    return {"kept": kept, "stopped": stopped, "failed": failed}
