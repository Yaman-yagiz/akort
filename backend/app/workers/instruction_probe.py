"""Talimat izleme sinamasi (cpu kuyrugu): sabit sinama setini oturuma gonderir.

Istemci yalnizca HTTP'dir; modeli motor calistirir. Sinamalar SIRAYLA gider
(transformers motoru istekleri zaten sirayla isler; vLLM'de de olcum
birbirini etkilemesin). Sicaklik 0: ayni model ayni sonucu verir.
"""

from __future__ import annotations

import uuid
from typing import Any

import httpx

from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.inference import InferenceSession, InstructionProbeRun
from app.services import inference as service
from app.services import instruction_probes, rag_answers

log = get_logger(__name__)

NOT_READY = "Oturum hazir degil; sinama baslatilamadi."


async def run_instruction_probe(ctx: dict[str, Any], run_id: str) -> dict[str, Any]:
    run_uuid = uuid.UUID(run_id)
    async with session_scope() as session:
        run = await session.get(InstructionProbeRun, run_uuid)
        if run is None:
            return {"status": "missing"}
        if run.status != "queued":
            return {"status": "skipped", "reason": run.status}
        record = await session.get(InferenceSession, run.session_id) if run.session_id else None
        if record is None or record.status != service.READY:
            run.status = "failed"
            run.error_message = NOT_READY
            run.finished_at = utcnow()
            return {"status": "failed"}
        run.status = "running"
        run.started_at = utcnow()
        base_url = service.job_base_url(record)
        model = record.served_model_name

    results: list[dict[str, Any]] = []
    timeout = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=60.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            for probe in instruction_probes.PROBES:
                reply = await rag_answers.generate(
                    client,
                    base_url,
                    model,
                    probe.messages(),
                    max_tokens=instruction_probes.MAX_TOKENS,
                )
                if reply.get("answer") is None:
                    # Yanitsiz sinama puanlanmaz; "uymadi" saymak yanlis olurdu.
                    results.append(
                        {
                            "key": probe.key,
                            "category": probe.category,
                            "placement": probe.placement,
                            "instruction": probe.instruction,
                            "question": probe.question,
                            "error": reply.get("error"),
                        }
                    )
                else:
                    results.append(
                        {
                            **instruction_probes.evaluate(probe, str(reply["answer"])),
                            "latency_ms": reply.get("latency_ms"),
                        }
                    )
                # Ilerleme: arayuz sinama sinama gorur.
                async with session_scope() as session:
                    run = await session.get(InstructionProbeRun, run_uuid)
                    if run is not None:
                        run.results_json = list(results)
    except Exception as exc:
        log.exception("inference.probe_failed", run=run_id, error=str(exc))
        async with session_scope() as session:
            run = await session.get(InstructionProbeRun, run_uuid)
            if run is not None:
                run.status = "failed"
                run.error_message = f"{type(exc).__name__}: {exc}"[:1000]
                run.finished_at = utcnow()
        return {"status": "failed"}

    summary = instruction_probes.summarize(results)
    async with session_scope() as session:
        run = await session.get(InstructionProbeRun, run_uuid)
        if run is not None:
            run.results_json = results
            run.summary_json = summary
            # Hicbir sinama yanit alamadiysa olcum yoktur.
            run.status = "failed" if summary["total"] == 0 else "completed"
            if summary["total"] == 0:
                run.error_message = "Hicbir sinama yanit alamadi; motorun ciktisina bakin."
            run.finished_at = utcnow()
    return {"status": "completed", "passed": summary["passed"], "total": summary["total"]}
