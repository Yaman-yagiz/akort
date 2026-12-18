"""Retrieval indexing and evaluation tasks (ADR-0012).

These tasks run on the CPU queue. Embedding generation benefits from a GPU but does
not require one; small encoder models (from bert-tiny to e5-base) run at an
acceptable speed on the CPU and leave the VRAM to training.

Models are loaded in the worker process, not in a separate interpreter: this is an
inference job, not TRAINING; the container contract (Section 6.1) applies to
training. Still, no string from the user is ever executed as a command; the model
reference comes from the platform catalog or a registered model
version.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shutil
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.compute import get_provider
from app.compute.base import EXIT_CODE_TO_ERROR, EXIT_SUCCESS, RunOutcome, RunSpec
from app.core.config import settings
from app.core.logging import get_logger
from app.core.security import create_job_token
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.rag import (
    RagChunk,
    RagEmbedding,
    RagEvaluation,
    RagIndex,
    RagQuerySet,
)
from app.services import admission, hf_access, scoped_credentials, storage
from app.services import rag as rag_service
from app.services.queue import QUEUE_GPU
from app.workers import supervision

log = get_logger(__name__)

# Number of chunks embedded at once. A trade-off between memory and throughput;
# 64 is reasonable for small encoders.
EMBED_BATCH = 64


RAG_INDEX_IMAGE = "akort/rag-index:1"
RAG_INDEX_ENTRYPOINT = "python -u /app/embed.py"
# Subdirectory in the workspace where the model version's weights are downloaded.
# It is passed to the container as a relative name; the script loads only this
# directory inside the workspace (see embed.resolve_model_reference).
MODEL_VERSION_DIR = "model"

# Limit of the stored container output. The full log is not written to MinIO because
# this is a short-lived inference job; the last lines are enough for diagnosis.
CONTAINER_LOG_LINES = 60
CONTAINER_LOG_CHARS = 8000
# Longest wait for the output stream to drain after the process ends.
LOG_DRAIN_SECONDS = 5.0
# The cancel request of a running job is read at this interval.
CANCEL_POLL_SECONDS = 2.0
# Its share in the memory ledger (with multiple slots): embedding/reranking models
# are small (e5, bge); a few GB together with the container, torch and data.
RAG_MEMORY_MB = 6144

CancelCheck = Callable[[], Awaitable[bool]]


class RagCancelled(Exception):
    """The user cancelled the job; partial output is not written."""


def tail_of(lines: list[str]) -> str:
    """The last part of the container output to keep."""
    return "\n".join(lines[-CONTAINER_LOG_LINES:]).strip()[-CONTAINER_LOG_CHARS:]


class ContainerFailure(RuntimeError):
    """The container failed; its output is carried TOGETHER with the error.

    With a plain `RuntimeError` we only embedded the output inside the message, and
    when the message was trimmed to 4000 characters the output went first.
    """

    def __init__(self, message: str, *, container_log: str = "") -> None:
        super().__init__(message)
        self.container_log = container_log


# Limit of the stored error message (the UI shows only this).
ERROR_MESSAGE_CHARS = 4000
# Limit of the root cause line: some exceptions (weight lists) are very long.
ROOT_CAUSE_CHARS = 1000

# The exception line of a Python stack trace: "OSError: ...", "huggingface_hub.errors.
# HFValidationError: ...". The Reporter's "[ERROR] " prefix is accepted too.
_EXCEPTION_LINE = re.compile(
    r"^(?:\[[A-Z]+\]\s+)?((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception)\b(?::.*)?)$",
    re.MULTILINE,
)


def root_cause(log: str) -> str | None:
    """The LAST exception line in the output: in a chained error, the one raised last."""
    matches = _EXCEPTION_LINE.findall(log or "")
    return matches[-1].strip() if matches else None


def failure_message(exc: BaseException, *, limit: int = ERROR_MESSAGE_CHARS) -> str:
    """Stored error message: the ROOT CAUSE first, then the summary, then the output END.

    The previous version wrote `f"{exc}"[:4000]`; since the message carried the last
    60 lines of container output, trimming kept the START and dropped the real
    exception on the last line ("OSError: ... is not a valid model identifier").
    The UI shows only this message (BUG-rag-14).
    """
    log = str(getattr(exc, "container_log", "") or "")
    summary = str(exc) if isinstance(exc, ContainerFailure) else f"{type(exc).__name__}: {exc}"
    cause = root_cause(log)
    head = [f"Root cause: {cause[:ROOT_CAUSE_CHARS]}"] if cause else []
    head.append(summary[: max(0, limit - sum(len(part) + 1 for part in head))])
    message = "\n".join(head)
    marker = "\n--- end of container output ---\n"
    room = limit - len(message) - len(marker)
    if log and room > 200:
        message += marker + log[-room:]
    return message[:limit]


# Container exit reasons. The provider's generic message ("Training exited with a
# runtime error.") is the wrong term for an indexing job.
_EXIT_REASONS = {
    "runtime": "runtime error",
    "oom": "out of memory (OOM)",
    "cancelled": "cancelled",
}
_GENERIC_EXIT_MESSAGES = {message for _code, message in EXIT_CODE_TO_ERROR.values()}


def exit_reason(outcome: RunOutcome) -> str:
    """Exit reason; if the provider has a specific message, it is kept."""
    if outcome.error_message and outcome.error_message not in _GENERIC_EXIT_MESSAGES:
        return outcome.error_message
    return _EXIT_REASONS.get(outcome.error_code or "", outcome.error_code or "unknown error")


async def download_model_version(prefix: str, target: Path) -> int:
    """Downloads the model version's weights (source checkpoint prefix).

    The object key is turned into a relative path after the prefix; a key containing
    `..` or an absolute part is rejected so nothing is written outside the workspace.
    Returns: the number of files downloaded.
    """
    root = prefix.rstrip("/") + "/"
    objects = await storage.list_objects(settings.s3_bucket_artifacts, root)
    await asyncio.to_thread(target.mkdir, parents=True, exist_ok=True)
    resolved_target = await asyncio.to_thread(target.resolve)
    count = 0
    for item in objects:
        relative = item["key"][len(root) :]
        if not relative or relative.endswith("/"):
            continue
        destination = (target / relative).resolve()
        if not destination.is_relative_to(resolved_target):
            raise RuntimeError(f"Invalid object key: {item['key']!r}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            async for chunk in storage.iter_chunks(settings.s3_bucket_artifacts, item["key"]):
                handle.write(chunk)
        count += 1
    if count == 0:
        raise RuntimeError(f"Model version weights not found ({root}).")
    return count


async def _run_rag_container(
    *,
    job_id: uuid.UUID,
    model_ref: str,
    mode: str,
    rows: list[dict[str, Any]],
    input_name: str,
    output_name: str,
    purpose: str,
    normalized: bool = True,
    text_role: str | None = None,
    prefix_policy: str | None = None,
    model_source: str = "hub",
    gpu: bool = False,
    cancel_requested: CancelCheck | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs embedding generation in a container and reads the vectors back.

    The API and the worker share the same image; adding torch there would mean
    ~2.5 GB extra on every deployment. Like training, embedding generation is a heavy
    compute job and takes the same path (ADR-0012).

    `purpose` is the job's name in the error message ("Indexing", "Evaluation
    (query embedding)"). `text_role` (passage | query) and `prefix_policy`
    (auto | none | e5) determine the prefix the model expects in embedding mode.

    `gpu`: the container gets a GPU (the job is in the GPU lane). `cancel_requested`:
    the running container is stopped on a cancel request and `RagCancelled` is raised.
    """
    provider = get_provider()
    # The container writes only to its own log prefix; no root credentials are given.
    # If none can be obtained, `ScopedCredentialsError` fails the job with the reason.
    s3_credentials = (
        await scoped_credentials.issue(scoped_credentials.rag_scope(job_id))
        if scoped_credentials.wanted(getattr(provider, "kind", None))
        else None
    )
    workspace = Path(settings.host_workspace_root) / f"rag-{job_id}-{mode}"
    for sub in ("data", "output", "cache/hf", "logs"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)

    with (workspace / "data" / input_name).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Fine-tuned model version (BUG-rag-8): the weights are downloaded into the
    # workspace and the container gets the relative directory name. The prefix policy (e5
    # "query:"/"passage:") is derived from the version's BASE model; the directory name
    # says nothing about the model family.
    prefix_model_ref: str | None = None
    version_id = rag_service.model_version_id_from_ref(model_ref)
    if version_id is not None:
        async with session_scope() as session:
            weights = await rag_service.model_version_weights(
                session, version_id, purpose="rerank" if mode == "rerank" else "embed"
            )
        await download_model_version(weights.checkpoint_prefix, workspace / MODEL_VERSION_DIR)
        model_ref = MODEL_VERSION_DIR
        model_source = "model-version"
        prefix_model_ref = weights.base_model_ref

    container_config: dict[str, Any] = {
        "normalize": normalized,
        "batch_size": EMBED_BATCH,
        "seed": 42,
        # `hub`: the container does NOT LOAD the reference as a local path; only a
        # path from the catalog (defined by the admin) is exempt.
        "model_source": model_source,
    }
    if text_role is not None:
        container_config["text_role"] = text_role
    if prefix_policy is not None:
        container_config["prefix_policy"] = prefix_policy
    if prefix_model_ref:
        container_config["prefix_model_ref"] = prefix_model_ref
    spec_payload = {
        "run_id": str(job_id),
        "model_ref": model_ref,
        "mode": mode,
        "config": container_config,
        "artifact_prefix": f"rag/{job_id}",
        "output_dir": "/workspace/output",
        "data_dir": "/workspace/data",
        "row_count": len(rows),
    }
    (workspace / "config.json").write_text(
        json.dumps(spec_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    run_spec = RunSpec(
        job_id=job_id,
        run_id=job_id,
        template_key="rag-index",
        image_ref=RAG_INDEX_IMAGE,
        entrypoint=RAG_INDEX_ENTRYPOINT,
        config=spec_payload,
        workspace_path=str(workspace),
        job_token=create_job_token(str(job_id), str(job_id)),
        # Embedding generation benefits from a GPU but does not require one. If the
        # job is in the GPU lane (the lane is idle, or Spark's single lane) it gets a
        # GPU; in the CPU lane the VRAM is left to training.
        gpu_required=gpu,
        allow_egress=settings.allow_training_egress,
        # P8: if the embedding/reranking model is in a gated/private repo.
        hf_access=await hf_access.for_refs([model_ref, prefix_model_ref]),
        s3_credentials=s3_credentials,
        # There is NO `TrainingRun` behind this job. Giving it the event endpoint made
        # "404 · Run bulunamadi" print for every event batch, and the
        # real errors got lost in that noise. What the container
        # says is stored below as `container_log`.
        reports_events=False,
    )

    log_lines: list[str] = []
    reservation_id: uuid.UUID | None = None
    try:
        try:
            # With more than one card it is placed automatically (services/gpu_devices).
            placement = await admission.reserve(
                kind=admission.RAG,
                ref_id=job_id,
                label=f"RAG {purpose.lower()}",
                memory_mb=RAG_MEMORY_MB,
                should_stop=cancel_requested,
                gpu=gpu,
            )
        except admission.AdmissionCancelled as exc:
            raise RagCancelled from exc
        reservation_id = placement.reservation_id
        run_spec.device_index = placement.device_index
        launch = await provider.launch(run_spec)
        # The container gets a live runner (workers/supervision.py).
        async with supervision.supervise(
            provider,
            launch.container_id,
            on_interrupt=supervision.record_closer(run_spec, launch.container_id),
        ):

            async def _collect() -> None:
                async for line in provider.stream_logs(launch.container_id):
                    log_lines.append(line)

            # Without the container output an error stays an "unknown error";
            # it tells the user nothing.
            collector = asyncio.create_task(_collect())
            watcher = (
                asyncio.create_task(
                    _watch_cancellation(provider, launch.container_id, cancel_requested)
                )
                if cancel_requested is not None
                else None
            )
            try:
                outcome = await provider.wait(launch.container_id)
                # When the process ends, the last output lines may still be in the
                # stream, and the real exception is right there (the last line of the
                # stack trace). If the collector is cancelled at once the root cause is
                # lost; the stream gets a short wait to end on its own.
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(LOG_DRAIN_SECONDS):
                        await asyncio.shield(collector)
            finally:
                for task in (collector, watcher):
                    if task is None:
                        continue
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task

            await provider.cleanup(launch.container_id)
        if cancel_requested is not None and await cancel_requested():
            # Even if the container finished before the signal, the result is not written.
            raise RagCancelled
        if outcome.exit_code != EXIT_SUCCESS:
            # The output is NOT EMBEDDED in the message; `failure_message` puts the root
            # cause first and appends the END of the output.
            raise ContainerFailure(
                f"{purpose} container exited with code {outcome.exit_code}: "
                f"{exit_reason(outcome)}.",
                container_log=tail_of(log_lines),
            )

        meta = json.loads((workspace / "output" / "meta.json").read_text(encoding="utf-8"))
        produced: list[dict[str, Any]] = []
        with (workspace / "output" / output_name).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    produced.append(json.loads(line))
        # Stored on a successful run too: the container may have produced warnings
        # (e.g. the reranker failed to load and was silently skipped). Keeping the
        # output only on failure makes warnings invisible.
        meta["container_log"] = tail_of(log_lines)
        return produced, meta
    finally:
        await admission.release(reservation_id)
        shutil.rmtree(workspace, ignore_errors=True)


async def _watch_cancellation(
    provider: Any, container_id: str, cancel_requested: CancelCheck
) -> None:
    """Watches for a cancel request; on one, stops the container (SIGTERM, then SIGKILL)."""
    while True:
        await asyncio.sleep(CANCEL_POLL_SECONDS)
        if await cancel_requested():
            log.info("rag.cancel_requested", container=container_id[:12])
            await provider.cancel(
                container_id, grace_seconds=settings.job_container_stop_grace_seconds
            )
            return


def _index_cancel_check(index_id: uuid.UUID) -> CancelCheck:
    async def check() -> bool:
        async with session_scope() as session:
            index = await session.get(RagIndex, index_id)
            return index is not None and index.cancel_requested_at is not None

    return check


def _evaluation_cancel_check(evaluation_id: uuid.UUID) -> CancelCheck:
    async def check() -> bool:
        async with session_scope() as session:
            evaluation = await session.get(RagEvaluation, evaluation_id)
            return evaluation is not None and evaluation.cancel_requested_at is not None

    return check


async def use_gpu(ctx: dict[str, Any]) -> bool:
    """If the job is in the GPU lane and the node is CUDA, the container gets a GPU."""
    if ctx.get("lane") != QUEUE_GPU:
        return False
    from app.services.nodes import current_node

    async with session_scope() as session:
        node = await current_node(session)
    return node is not None and str(node.backend or "") == "cuda"


def reported_device(meta: dict[str, Any]) -> str | None:
    """Device the container reported (`cuda:0` -> `cuda`); None if it did not report."""
    value = str(meta.get("device") or "").split(":", 1)[0].strip()
    return value[:8] or None


async def _answer_target(session_id: uuid.UUID) -> tuple[str, str]:
    """Address and served name of the session that will answer; an error if not ready."""
    from app.models.inference import InferenceSession
    from app.services import inference

    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        if record is None or record.status != inference.READY:
            raise RuntimeError(
                "The inference session that generates the answers is not ready; "
                "the measurement was stopped."
            )
        return inference.job_base_url(record), record.served_model_name


async def _answer_queries(
    target: tuple[str, str],
    queries: list[dict[str, Any]],
    hits_by_position: dict[int, list[tuple[int, float]]],
    per_query: list[dict[str, Any]],
    corpus_id: uuid.UUID,
    generation: dict[str, Any],
    cancel_requested: CancelCheck | None = None,
) -> dict[str, Any]:
    """An answer from the session for each query with its top N chunks; writes `per_query`."""
    import httpx

    from app.services import rag_answers, rag_grounding

    base_url, model = target
    # 0 is a valid value (closed book); `or` would silently turn it into 5.
    configured = generation.get("context_top_n")
    top_n = rag_answers.DEFAULT_CONTEXT_TOP_N if configured is None else int(configured)
    max_tokens = int(generation.get("max_tokens") or rag_answers.DEFAULT_MAX_TOKENS)
    system_prompt = generation.get("system_prompt") or None
    # Grounding (rag_grounding): the answer is compared with the chunks given to the
    # model; in closed book the model sees no chunks, and the answer is still checked
    # against the same number of retrieved chunks (the source).
    check_n = top_n or rag_answers.DEFAULT_CONTEXT_TOP_N
    needed = {
        ordinal
        for hits in hits_by_position.values()
        for ordinal, _score in hits[: max(top_n, check_n)]
    }
    async with session_scope() as session:
        text_rows = (
            await session.execute(
                select(RagChunk.ordinal, RagChunk.text).where(
                    RagChunk.corpus_id == corpus_id, RagChunk.ordinal.in_(needed)
                )
            )
        ).all()
    chunk_text = {int(o): str(t) for o, t in text_rows}
    timeout = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=60.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        for position, entry in enumerate(queries):
            if cancel_requested is not None and position % 10 == 0 and await cancel_requested():
                raise RagCancelled
            contexts = [
                chunk_text.get(ordinal, "")
                for ordinal, _score in hits_by_position.get(position, [])[:top_n]
            ]
            messages = rag_answers.build_messages(
                str(entry["query"]), contexts, system_prompt, closed_book=top_n == 0
            )
            result = await rag_answers.generate(
                client, base_url, model, messages, max_tokens=max_tokens
            )
            per_query[position].update(result)
            per_query[position]["reference_answer"] = entry.get("reference_answer")
            if result.get("answer") is not None:
                sources = [
                    chunk_text.get(ordinal, "")
                    for ordinal, _score in hits_by_position.get(position, [])[:check_n]
                ]
                check = rag_grounding.grounding(str(result["answer"]), sources)
                per_query[position]["answer_support"] = check["support"]
                per_query[position]["unsupported_numbers"] = check["unsupported_numbers"]
    rag_answers.score_rows(per_query)
    answered = [row for row in per_query if row.get("answer") is not None]
    grounding = rag_grounding.summarize(
        [
            {
                "support": row.get("answer_support"),
                "unsupported_numbers": row.get("unsupported_numbers"),
            }
            for row in answered
        ]
    )
    return {
        **rag_answers.answer_metrics(per_query),
        **grounding,
        "grounding_sources": check_n,
        "model": model,
        "context_top_n": top_n,
        "closed_book": top_n == 0,
        "max_tokens": max_tokens,
    }


def embedding_info_from_meta(meta: dict[str, Any], *, chunk_count: int) -> dict[str, Any]:
    """Turns the embedding info the container reported into the index record's format.

    HOW the vectors were produced (prefix policy) and how many chunks the model
    TRUNCATED are kept in the index record; otherwise an index's numbers cannot be
    interpreted. An old container that reports no prefix policy embeds without a
    prefix ("none"); if truncation was not measured the values stay None ("not measured").
    """
    truncation = meta.get("truncation") or {}
    prefixes = meta.get("prefixes") or {}
    return {
        "prefix_policy": str(meta.get("prefix_policy") or "none"),
        "passage_prefix": str(prefixes.get("passage", "")),
        "query_prefix": str(prefixes.get("query", "")),
        "max_seq_length": truncation.get("max_seq_length"),
        "chunk_count": chunk_count,
        "truncated_chunk_count": truncation.get("truncated_count"),
        "truncated_ratio": truncation.get("truncated_ratio"),
        "token_count_max": truncation.get("token_count_max"),
        "seen_fraction_mean": truncation.get("seen_fraction_mean"),
    }


async def build_rag_index(ctx: dict[str, Any], index_id: str) -> dict[str, Any]:
    """Embeds all chunks of the corpus with the chosen model."""
    supervision.start_clock(ctx)
    index_uuid = uuid.UUID(index_id)

    async with session_scope() as session:
        index = (
            await session.execute(select(RagIndex).where(RagIndex.id == index_uuid))
        ).scalar_one_or_none()
        if index is None:
            return {"status": "missing"}
        if index.status not in {"pending", "failed"}:
            return {"status": "skipped", "reason": index.status}
        index.status = "running"
        index.started_at = utcnow()
        index.error_message = None
        # On a rebuild the old measurement info does not describe the new vectors.
        index.embedding_info = {}
        corpus_id = index.corpus_id
        model_ref = index.model_ref
        model_source = "catalog" if index.base_model_id else "hub"
        normalized = index.normalized

    cancelled = _index_cancel_check(index_uuid)
    try:
        gpu = await use_gpu(ctx)
        async with session_scope() as session:
            chunk_rows = (
                await session.execute(
                    select(RagChunk.id, RagChunk.ordinal, RagChunk.text)
                    .where(RagChunk.corpus_id == corpus_id)
                    .order_by(RagChunk.ordinal)
                )
            ).all()
        if not chunk_rows:
            raise RuntimeError("The corpus has no chunks.")

        chunk_id_by_ordinal = {int(ordinal): chunk_id for chunk_id, ordinal, _ in chunk_rows}
        payload = [
            {"ordinal": int(ordinal), "text": str(text)} for _id, ordinal, text in chunk_rows
        ]

        produced, meta = await _run_rag_container(
            job_id=index_uuid,
            model_ref=model_ref,
            mode="embed",
            rows=payload,
            input_name="chunks.jsonl",
            output_name="embeddings.jsonl",
            purpose="Indexing",
            normalized=normalized,
            text_role="passage",
            model_source=model_source,
            # The policy is derived from the model family in the container and reported
            # back in meta; what is recorded is the policy APPLIED.
            prefix_policy="auto",
            gpu=gpu,
            cancel_requested=cancelled,
        )
        vectors = [(int(row["ordinal"]), [float(v) for v in row["vector"]]) for row in produced]
        dimensions = int(meta["dimensions"])
        if len(vectors) != len(payload):
            raise RuntimeError(f"Expected {len(payload)} vectors, got {len(vectors)}.")
        info = embedding_info_from_meta(meta, chunk_count=len(payload))

        async with session_scope() as session:
            # Re-indexing: old vectors are cleared, otherwise the vectors of two
            # models would mix in the same index.
            await rag_service.clear_index(session, index_uuid)
            session.add_all(
                [
                    RagEmbedding(
                        index_id=index_uuid,
                        chunk_id=chunk_id_by_ordinal[ordinal],
                        # Fixed-size column: padded while preserving cosine.
                        embedding=rag_service.pad_vector(vector),
                    )
                    for ordinal, vector in vectors
                ]
            )
            index = (
                await session.execute(select(RagIndex).where(RagIndex.id == index_uuid))
            ).scalar_one()
            index.status = "ready"
            index.dimensions = dimensions
            index.embedded_count = len(vectors)
            index.embedding_info = info
            index.container_log = meta.get("container_log")
            index.device = reported_device(meta)
            index.finished_at = utcnow()

        log.info(
            "rag.index_ready",
            index=index_id,
            chunks=len(vectors),
            dimensions=dimensions,
            prefix_policy=info.get("prefix_policy"),
            truncated=info.get("truncated_chunk_count"),
        )
        return {"status": "ready", "embedded": len(vectors), "dimensions": dimensions}

    except Exception as exc:
        if isinstance(exc, RagCancelled):
            log.info("rag.index_cancelled", index=index_id)
        else:
            log.exception("rag.index_failed", index=index_id, error=str(exc))
        async with session_scope() as session:
            index = (
                await session.execute(select(RagIndex).where(RagIndex.id == index_uuid))
            ).scalar_one_or_none()
            if index is not None and index.cancel_requested_at is not None:
                # Cancellation was requested: stopping the container is not an error.
                # The previous vectors (re-indexing) were not deleted.
                rag_service.mark_index_cancelled(index)
                return {"status": "cancelled"}
            if index is not None:
                index.status = "failed"
                index.error_message = failure_message(exc)
                # Even if the error message is trimmed, the full output stays in its own column.
                index.container_log = getattr(exc, "container_log", None) or index.container_log
                index.finished_at = utcnow()
        return {"status": "failed", "error": str(exc)[:200]}


async def run_rag_evaluation(ctx: dict[str, Any], evaluation_id: str) -> dict[str, Any]:
    """Runs the query set against the index and computes the metrics.

    Model loading is still done in the container; the worker only does the vector
    search (plain SQL) and the metric computation.
    """
    supervision.start_clock(ctx)
    evaluation_uuid = uuid.UUID(evaluation_id)

    async with session_scope() as session:
        evaluation = (
            await session.execute(select(RagEvaluation).where(RagEvaluation.id == evaluation_uuid))
        ).scalar_one_or_none()
        if evaluation is None:
            return {"status": "missing"}
        if evaluation.status != "queued":
            return {"status": "skipped", "reason": evaluation.status}
        evaluation.status = "running"
        evaluation.started_at = utcnow()

        index = (
            await session.execute(select(RagIndex).where(RagIndex.id == evaluation.index_id))
        ).scalar_one()
        query_set = (
            await session.execute(
                select(RagQuerySet).where(RagQuerySet.id == evaluation.query_set_id)
            )
        ).scalar_one()
        model_ref = index.model_ref
        model_source = "catalog" if index.base_model_id else "hub"
        normalized = index.normalized
        index_id = index.id
        corpus_id = index.corpus_id
        # Queries are embedded with the QUERY side of the prefix policy the chunks were
        # embedded with. An index without a record (built before this version) was
        # embedded without a prefix; queries are too, so both sides stay consistent.
        query_prefix_policy = str((index.embedding_info or {}).get("prefix_policy") or "none")
        top_k = evaluation.top_k
        # Reading it after the session closes raises `MissingGreenlet`:
        # `session_scope` commits on exit and SQLAlchemy expires the
        # attributes. The value is taken here, while the session is open.
        mode = str(evaluation.retrieval_mode or "vector")
        rerank_top_n = evaluation.rerank_top_n
        reranker_ref = evaluation.reranker_model_ref
        queries = list(query_set.queries_json or [])
        # End to end: an inference session generates an answer from the retrieved chunks.
        generation = dict(evaluation.generation_json or {})
        answer_session_id = evaluation.inference_session_id

    # Evaluation can run TWO containers (embedding + reranking). The
    # output of both is stored: that the reranker never
    # ran (B7) was visible only in the second container's output.
    container_logs: list[str] = []

    devices: list[str] = []

    def remember(label: str, meta: dict[str, Any]) -> None:
        text = str(meta.get("container_log") or "").strip()
        if text:
            container_logs.append(f"--- {label} ---\n{text}")
        device = reported_device(meta)
        if device:
            devices.append(device)

    cancelled = _evaluation_cancel_check(evaluation_uuid)
    try:
        gpu = await use_gpu(ctx)
        # 1) Embed the queries (container).
        query_rows = [
            {"ordinal": position, "text": str(entry["query"])}
            for position, entry in enumerate(queries)
        ]
        produced, embed_meta = await _run_rag_container(
            job_id=evaluation_uuid,
            model_ref=model_ref,
            mode="embed",
            rows=query_rows,
            input_name="chunks.jsonl",
            output_name="embeddings.jsonl",
            purpose="Evaluation (query embedding)",
            normalized=normalized,
            text_role="query",
            model_source=model_source,
            prefix_policy=query_prefix_policy,
            gpu=gpu,
            cancel_requested=cancelled,
        )
        remember("query embedding", embed_meta)
        vector_by_position = {
            int(row["ordinal"]): [float(v) for v in row["vector"]] for row in produced
        }

        # 2) Search (plain SQL, no model needed).
        candidate_k = rerank_top_n or top_k
        hits_by_position: dict[int, list[tuple[int, float]]] = {}
        async with session_scope() as session:
            for position in range(len(queries)):
                vector = vector_by_position.get(position)
                if vector is None:
                    hits_by_position[position] = []
                    continue
                if mode == "keyword":
                    hits_by_position[position] = await rag_service.keyword_search(
                        session,
                        corpus_id=corpus_id,
                        query=str(queries[position].get("query", "")),
                        top_k=candidate_k,
                    )
                elif mode == "hybrid":
                    hits_by_position[position] = await rag_service.hybrid_search(
                        session,
                        index_id=index_id,
                        corpus_id=corpus_id,
                        query_vector=vector,
                        query_text=str(queries[position].get("query", "")),
                        top_k=candidate_k,
                    )
                else:
                    hits_by_position[position] = await rag_service.search(
                        session, index_id=index_id, query_vector=vector, top_k=candidate_k
                    )

        # 3) Rerank if requested (container).
        rerank_scores: dict[int, float] = {}
        if reranker_ref:
            async with session_scope() as session:
                needed = {o for hits in hits_by_position.values() for o, _ in hits}
                text_rows = (
                    await session.execute(
                        select(RagChunk.ordinal, RagChunk.text).where(
                            RagChunk.corpus_id == corpus_id, RagChunk.ordinal.in_(needed)
                        )
                    )
                ).all()
            chunk_text = {int(o): str(t) for o, t in text_rows}

            pairs: list[dict[str, Any]] = []
            pair_index: list[tuple[int, int]] = []
            for position, hits in hits_by_position.items():
                for ordinal, _score in hits:
                    pairs.append(
                        {
                            "id": len(pairs),
                            "query": str(queries[position]["query"]),
                            "document": chunk_text.get(ordinal, ""),
                        }
                    )
                    pair_index.append((position, ordinal))

            if pairs:
                scored, rerank_meta = await _run_rag_container(
                    job_id=evaluation_uuid,
                    model_ref=reranker_ref,
                    mode="rerank",
                    rows=pairs,
                    input_name="pairs.jsonl",
                    output_name="scores.jsonl",
                    purpose="Evaluation (reranking)",
                    gpu=gpu,
                    cancel_requested=cancelled,
                )
                remember("reranking", rerank_meta)
                for row in scored:
                    rerank_scores[int(row["id"])] = float(row["score"])

                regrouped: dict[int, list[tuple[int, float]]] = {}
                for pair_id, (position, ordinal) in enumerate(pair_index):
                    regrouped.setdefault(position, []).append(
                        (ordinal, rerank_scores.get(pair_id, 0.0))
                    )
                for position, items in regrouped.items():
                    items.sort(key=lambda item: item[1], reverse=True)
                    hits_by_position[position] = items

        # 4) Metrics.
        outcomes: list[rag_service.QueryOutcome] = []
        per_query: list[dict[str, Any]] = []
        for position, entry in enumerate(queries):
            hits = hits_by_position.get(position, [])[:top_k]
            retrieved = [ordinal for ordinal, _ in hits]
            scores = [round(score, 6) for _, score in hits]
            relevant = set(entry.get("relevant_chunk_ordinals") or [])
            outcomes.append(
                rag_service.QueryOutcome(
                    query=str(entry["query"]),
                    relevant=relevant,
                    retrieved=retrieved,
                    scores=scores,
                )
            )
            per_query.append(
                {
                    "query": str(entry["query"]),
                    "relevant": sorted(relevant),
                    "retrieved": retrieved,
                    "scores": scores,
                    "hit": bool(set(retrieved) & relevant),
                }
            )

        metrics: dict[str, Any] = dict(
            rag_service.retrieval_metrics(outcomes, rag_service.metric_k_values(top_k))
        )

        # 5) Generate answers if requested (inference session, HTTP).
        if answer_session_id is not None:
            if await cancelled():
                raise RagCancelled
            metrics["answers"] = await _answer_queries(
                await _answer_target(answer_session_id),
                queries,
                hits_by_position,
                per_query,
                corpus_id,
                generation,
                cancelled,
            )

        async with session_scope() as session:
            evaluation = (
                await session.execute(
                    select(RagEvaluation).where(RagEvaluation.id == evaluation_uuid)
                )
            ).scalar_one()
            evaluation.status = "completed"
            evaluation.results_json = metrics
            evaluation.per_query_json = per_query
            evaluation.container_log = "\n\n".join(container_logs) or None
            # Several containers: if one ran on the CPU, the record says CPU.
            evaluation.device = "cpu" if "cpu" in devices else (devices[0] if devices else None)
            evaluation.finished_at = utcnow()

        log.info("rag.evaluation_completed", evaluation=evaluation_id, queries=len(queries))
        return {"status": "completed", "metrics": metrics}

    except Exception as exc:
        if isinstance(exc, RagCancelled):
            log.info("rag.evaluation_cancelled", evaluation=evaluation_id)
        else:
            log.exception("rag.evaluation_failed", evaluation=evaluation_id, error=str(exc))
        async with session_scope() as session:
            evaluation = (
                await session.execute(
                    select(RagEvaluation).where(RagEvaluation.id == evaluation_uuid)
                )
            ).scalar_one_or_none()
            if evaluation is not None and evaluation.cancel_requested_at is not None:
                rag_service.mark_evaluation_cancelled(evaluation)
                return {"status": "cancelled"}
            if evaluation is not None:
                evaluation.status = "failed"
                evaluation.error_message = failure_message(exc)
                failed_log = getattr(exc, "container_log", "")
                if failed_log:
                    container_logs.append(f"--- failed container ---\n{failed_log}")
                evaluation.container_log = "\n\n".join(container_logs) or None
                evaluation.finished_at = utcnow()
        return {"status": "failed", "error": str(exc)[:200]}
