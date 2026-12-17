"""Retrieval indeksleme ve degerlendirme gorevleri (ADR-0012).

Bu gorevler CPU kuyrugunda calisir. Gomme uretimi GPU'dan fayda saglar ama
zorunlu degildir; kucuk encoder modelleri (bert-tiny'den e5-base'e) CPU'da
kabul edilebilir hizda calisir ve VRAM'i egitime birakir.

Modeller ayri bir yorumlayicida degil, worker surecinde yuklenir: bu bir
EGITIM degil, cikarim islemidir; konteyner sozlesmesi (Bolum 6.1) egitim
icin gecerlidir. Yine de kullanicidan gelen hicbir dize komut olarak
yurutulmez; model referansi platform katalogundan veya kayitli bir model
versiyonundan gelir.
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

# Bir seferde gomulen parca sayisi. Bellek ile verim arasindaki denge;
# kucuk encoder'larda 64 makul.
EMBED_BATCH = 64


RAG_INDEX_IMAGE = "akort/rag-index:1"
RAG_INDEX_ENTRYPOINT = "python -u /app/embed.py"
# Model versiyonu agirliklarinin calisma alaninda indirildigi alt dizin.
# Konteynere goreli ad olarak verilir; betik yalnizca calisma alani icindeki
# bu dizini yukler (bkz. embed.resolve_model_reference).
MODEL_VERSION_DIR = "model"

# Saklanan konteyner ciktisinin siniri. Tam log MinIO'ya yazilmaz cunku
# bu kisa omurlu bir cikarim isidir; teshis icin son satirlar yeter.
CONTAINER_LOG_LINES = 60
CONTAINER_LOG_CHARS = 8000
# Surec bittikten sonra cikti akisinin bosalmasi icin beklenen en uzun sure.
LOG_DRAIN_SECONDS = 5.0
# Calisan isin iptal istegi bu aralikla okunur.
CANCEL_POLL_SECONDS = 2.0
# Bellek defterindeki payi (coklu yuvada): gomme/yeniden siralama modelleri
# kucuktur (e5, bge); konteyner, torch ve veri ile birlikte birkac GB.
RAG_MEMORY_MB = 6144

CancelCheck = Callable[[], Awaitable[bool]]


class RagCancelled(Exception):
    """Kullanici isi iptal etti; yarim cikti yazilmaz."""


def tail_of(lines: list[str]) -> str:
    """Konteyner ciktisinin saklanacak son parcasi."""
    return "\n".join(lines[-CONTAINER_LOG_LINES:]).strip()[-CONTAINER_LOG_CHARS:]


class ContainerFailure(RuntimeError):
    """Konteyner dustu; ciktisi da hatayla BIRLIKTE tasinir.

    Duz `RuntimeError` ile ciktiyi yalnizca mesajin icine gomuyorduk ve
    mesaj 4000 karaktere kirpilinca once cikti gidiyordu.
    """

    def __init__(self, message: str, *, container_log: str = "") -> None:
        super().__init__(message)
        self.container_log = container_log


# Kayitli hata mesajinin siniri (arayuz yalnizca bunu gosterir).
ERROR_MESSAGE_CHARS = 4000
# Kok neden satirinin siniri: bazi istisnalar (agirlik listeleri) cok uzun.
ROOT_CAUSE_CHARS = 1000

# Python yigin izinin istisna satiri: "OSError: ...", "huggingface_hub.errors.
# HFValidationError: ...". Reporter'in "[ERROR] " oneki de kabul edilir.
_EXCEPTION_LINE = re.compile(
    r"^(?:\[[A-Z]+\]\s+)?((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception)\b(?::.*)?)$",
    re.MULTILINE,
)


def root_cause(log: str) -> str | None:
    """Ciktidaki SON istisna satiri: zincirli hatada en son firlatilan."""
    matches = _EXCEPTION_LINE.findall(log or "")
    return matches[-1].strip() if matches else None


def failure_message(exc: BaseException, *, limit: int = ERROR_MESSAGE_CHARS) -> str:
    """Kayitli hata mesaji: once KOK NEDEN, sonra ozet, sonra ciktinin SONU.

    Onceki surum `f"{exc}"[:4000]` yaziyordu; mesaj konteyner ciktisinin
    son 60 satirini tasidigi icin kesme BASI tutuyor, son satirdaki asil
    istisna ("OSError: ... is not a valid model identifier") gidiyordu.
    Arayuz yalnizca bu mesaji gosterir (BUG-rag-14).
    """
    log = str(getattr(exc, "container_log", "") or "")
    summary = str(exc) if isinstance(exc, ContainerFailure) else f"{type(exc).__name__}: {exc}"
    cause = root_cause(log)
    head = [f"Kok neden: {cause[:ROOT_CAUSE_CHARS]}"] if cause else []
    head.append(summary[: max(0, limit - sum(len(part) + 1 for part in head))])
    message = "\n".join(head)
    marker = "\n--- konteyner ciktisinin sonu ---\n"
    room = limit - len(message) - len(marker)
    if log and room > 200:
        message += marker + log[-room:]
    return message[:limit]


# Konteyner cikis nedenleri. Saglayicinin genel mesaji ("Egitim calisma
# zamani hatasiyla sonlandi.") bir indeksleme isi icin yanlis terimdir.
_EXIT_REASONS = {
    "runtime": "calisma zamani hatasi",
    "oom": "bellek yetersiz (OOM)",
    "cancelled": "iptal edildi",
}
_GENERIC_EXIT_MESSAGES = {message for _code, message in EXIT_CODE_TO_ERROR.values()}


def exit_reason(outcome: RunOutcome) -> str:
    """Cikis nedeni; saglayicinin ozgul bir mesaji varsa o korunur."""
    if outcome.error_message and outcome.error_message not in _GENERIC_EXIT_MESSAGES:
        return outcome.error_message
    return _EXIT_REASONS.get(outcome.error_code or "", outcome.error_code or "bilinmeyen hata")


async def download_model_version(prefix: str, target: Path) -> int:
    """Model versiyonunun agirliklarini (kaynak checkpoint oneki) indirir.

    Nesne anahtari onekten sonra goreli yola donusturulur; `..` ya da mutlak
    parca iceren anahtar calisma alaninin disina yazilmasin diye reddedilir.
    Donus: indirilen dosya sayisi.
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
            raise RuntimeError(f"Gecersiz nesne anahtari: {item['key']!r}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            async for chunk in storage.iter_chunks(settings.s3_bucket_artifacts, item["key"]):
                handle.write(chunk)
        count += 1
    if count == 0:
        raise RuntimeError(f"Model versiyonunun agirliklari bulunamadi ({root}).")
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
    """Gomme uretimini konteynerde calistirir ve vektorleri geri okur.

    API ve worker ayni image'i paylasir; oraya torch eklemek her dagitimda
    ~2.5 GB ek maliyet demekti. Gomme uretimi de egitim gibi agir bir hesap
    isidir ve ayni yoldan gecer (ADR-0012).

    `purpose` hata mesajinda isin adidir ("Indeksleme", "Degerlendirme
    (sorgu gomme)"). `text_role` (passage | query) ve `prefix_policy`
    (auto | none | e5) gomme kipinde modelin bekledigi onegi belirler.

    `gpu`: konteyner GPU alir (is GPU seridinde). `cancel_requested`: calisan
    konteyner iptal istenince durdurulur ve `RagCancelled` firlatilir.
    """
    provider = get_provider()
    # Konteyner yalnizca kendi log onegine yazar; root kimligi verilmez.
    # Alinamazsa `ScopedCredentialsError` isi nedeniyle `failed` yapar.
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

    # Ince ayarli model versiyonu (BUG-rag-8): agirliklar calisma alanina
    # indirilir, konteynere goreli dizin adi verilir. Onek politikasi (e5
    # "query:"/"passage:") versiyonun TABAN modelinden cikarilir; dizin adi
    # model ailesini soylemez.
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
        # `hub`: konteyner referansi yerel yol olarak YUKLEMEZ; yalnizca
        # katalogdan gelen (yoneticinin tanimladigi) yol muaftir.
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
        # Gomme uretimi GPU'dan fayda saglar ama zorunlu degildir. Is GPU
        # seridindeyse (serit bos ya da Spark'in tek seridi) GPU alir; CPU
        # seridinde VRAM egitime birakilir.
        gpu_required=gpu,
        allow_egress=settings.allow_training_egress,
        # P8: gomme/yeniden siralama modeli kapali/ozel bir depodaysa.
        hf_access=await hf_access.for_refs([model_ref, prefix_model_ref]),
        s3_credentials=s3_credentials,
        # Bu isin arkasinda `TrainingRun` YOK. Olay ucunu vermek, her olay
        # grubu icin "404 · Run bulunamadi" basilmasina yol aciyordu ve
        # gercek hatalar o gurultunun icinde kayboluyordu. Konteynerin
        # soyledikleri asagida `container_log` olarak saklanir.
        reports_events=False,
    )

    log_lines: list[str] = []
    reservation_id: uuid.UUID | None = None
    try:
        try:
            # Birden fazla kartta otomatik yerlesir (services/gpu_devices).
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
        # Konteynerin yasayan bir kosucusu olur (workers/supervision.py).
        async with supervision.supervise(
            provider,
            launch.container_id,
            on_interrupt=supervision.record_closer(run_spec, launch.container_id),
        ):

            async def _collect() -> None:
                async for line in provider.stream_logs(launch.container_id):
                    log_lines.append(line)

            # Konteyner ciktisi olmadan bir hata "bilinmeyen hata" olarak kalir;
            # kullaniciya hicbir sey soylemez.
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
                # Surec bittiginde ciktinin son satirlari hala akista olabilir ve
                # asil istisna tam da oradadir (yigin izinin son satiri). Toplayici
                # hemen iptal edilirse kok neden kaybolur; akisin kendiliginden
                # bitmesi kisa bir sure beklenir.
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
            # Konteyner sinyalden once bitmis olsa bile sonuc yazilmaz.
            raise RagCancelled
        if outcome.exit_code != EXIT_SUCCESS:
            # Cikti mesaja GOMULMEZ; `failure_message` kok nedeni one alip
            # ciktinin SONUNU ekler.
            raise ContainerFailure(
                f"{purpose} konteyneri {outcome.exit_code} koduyla sonlandi: "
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
        # Basarili kosuda da saklanir: konteyner uyari uretmis olabilir
        # (ornegin reranker yuklenemedi ve sessizce atlandi). Ciktiyi
        # yalnizca hata halinde tutmak, uyarilari gorunmez kilar.
        meta["container_log"] = tail_of(log_lines)
        return produced, meta
    finally:
        await admission.release(reservation_id)
        shutil.rmtree(workspace, ignore_errors=True)


async def _watch_cancellation(
    provider: Any, container_id: str, cancel_requested: CancelCheck
) -> None:
    """Iptal istegini izler; geldiginde konteyneri durdurur (SIGTERM, sonra SIGKILL)."""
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
    """Is GPU seridinde ve dugum CUDA ise konteyner GPU alir."""
    if ctx.get("lane") != QUEUE_GPU:
        return False
    from app.services.nodes import current_node

    async with session_scope() as session:
        node = await current_node(session)
    return node is not None and str(node.backend or "") == "cuda"


def reported_device(meta: dict[str, Any]) -> str | None:
    """Konteynerin bildirdigi cihaz (`cuda:0` -> `cuda`); bildirmediyse None."""
    value = str(meta.get("device") or "").split(":", 1)[0].strip()
    return value[:8] or None


async def _answer_target(session_id: uuid.UUID) -> tuple[str, str]:
    """Yanit uretecek oturumun adresi ve yayin adi; hazir degilse hata."""
    from app.models.inference import InferenceSession
    from app.services import inference

    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        if record is None or record.status != inference.READY:
            raise RuntimeError("Yanit uretecek cikarim oturumu hazir degil; olcum durduruldu.")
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
    """Her sorgu icin ilk N parcayla oturumdan yanit; `per_query`'ye yazar."""
    import httpx

    from app.services import rag_answers, rag_grounding

    base_url, model = target
    # 0 gecerli bir degerdir (kapali kitap); `or` onu sessizce 5'e cevirirdi.
    configured = generation.get("context_top_n")
    top_n = rag_answers.DEFAULT_CONTEXT_TOP_N if configured is None else int(configured)
    max_tokens = int(generation.get("max_tokens") or rag_answers.DEFAULT_MAX_TOKENS)
    system_prompt = generation.get("system_prompt") or None
    # Kaynaga dayanma (rag_grounding): cevap modele verilen parcalarla
    # karsilastirilir; kapali kitapta model parca gormez, cevap yine ayni
    # sayidaki getirilen parcaya (kaynaga) karsi denetlenir.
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
    """Konteynerin bildirdigi gomme bilgisini indeks kaydinin bicimine cevirir.

    Vektorlerin NASIL uretildigi (onek politikasi) ve modelin kac parcayi
    KESTIGI indeks kaydinda durur; aksi halde bir indeksin sayilari
    yorumlanamaz. Onek politikasi bildirmeyen eski konteyner oneksiz gomer
    ("none"); kesme olculmemisse degerler None kalir ("olculmedi").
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
    """Korpusun tum parcalarini secilen modelle gomer."""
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
        # Yeniden kurulumda eski olcum bilgisi yeni vektorleri tarif etmez.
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
            raise RuntimeError("Korpusta parca yok.")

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
            purpose="Indeksleme",
            normalized=normalized,
            text_role="passage",
            model_source=model_source,
            # Politika model ailesinden konteynerde cikarilir ve meta'da
            # geri bildirilir; kaydedilen, UYGULANAN politikadir.
            prefix_policy="auto",
            gpu=gpu,
            cancel_requested=cancelled,
        )
        vectors = [(int(row["ordinal"]), [float(v) for v in row["vector"]]) for row in produced]
        dimensions = int(meta["dimensions"])
        if len(vectors) != len(payload):
            raise RuntimeError(f"Beklenen {len(payload)} vektor, gelen {len(vectors)}.")
        info = embedding_info_from_meta(meta, chunk_count=len(payload))

        async with session_scope() as session:
            # Yeniden indeksleme: eski vektorler temizlenir, aksi halde iki
            # modelin vektorleri ayni indekste karisirdi.
            await rag_service.clear_index(session, index_uuid)
            session.add_all(
                [
                    RagEmbedding(
                        index_id=index_uuid,
                        chunk_id=chunk_id_by_ordinal[ordinal],
                        # Sabit boyutlu kolon: kosinus korunarak doldurulur.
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
                # Iptal istenmisti: konteynerin durdurulmasi hata degildir.
                # Onceki vektorler (yeniden indeksleme) silinmedi.
                rag_service.mark_index_cancelled(index)
                return {"status": "cancelled"}
            if index is not None:
                index.status = "failed"
                index.error_message = failure_message(exc)
                # Hata mesaji kirpilsa bile cikti ayri sutunda tam kalir.
                index.container_log = getattr(exc, "container_log", None) or index.container_log
                index.finished_at = utcnow()
        return {"status": "failed", "error": str(exc)[:200]}


async def run_rag_evaluation(ctx: dict[str, Any], evaluation_id: str) -> dict[str, Any]:
    """Sorgu kumesini indekse karsi calistirir ve metrikleri hesaplar.

    Model yukleme yine konteynerde yapilir; worker yalnizca vektor aramasi
    (saf SQL) ve metrik hesabi yapar.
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
        # Sorgular, parcalarin gomuldugu onek politikasinin SORGU tarafiyla
        # gomulur. Kaydi olmayan (bu surumden once kurulmus) indeks oneksiz
        # gomulmustur; sorgular da oneksiz gomulur ki iki taraf tutarli olsun.
        query_prefix_policy = str((index.embedding_info or {}).get("prefix_policy") or "none")
        top_k = evaluation.top_k
        # Oturum kapandiktan sonra okunursa `MissingGreenlet` verir:
        # `session_scope` cikista commit eder ve SQLAlchemy nitelikleri
        # gecersiz kilar. Deger burada, oturum acikken alinir.
        mode = str(evaluation.retrieval_mode or "vector")
        rerank_top_n = evaluation.rerank_top_n
        reranker_ref = evaluation.reranker_model_ref
        queries = list(query_set.queries_json or [])
        # Uctan uca: getirilen parcalarla bir cikarim oturumu yanit uretir.
        generation = dict(evaluation.generation_json or {})
        answer_session_id = evaluation.inference_session_id

    # Degerlendirme IKI konteyner calistirabilir (gomme + yeniden
    # siralama). Ikisinin de ciktisi saklanir: reranker'in hic
    # calismadigi (B7) yalnizca ikinci konteynerin ciktisinda goruluyordu.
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
        # 1) Sorgulari gom (konteyner).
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
            purpose="Degerlendirme (sorgu gomme)",
            normalized=normalized,
            text_role="query",
            model_source=model_source,
            prefix_policy=query_prefix_policy,
            gpu=gpu,
            cancel_requested=cancelled,
        )
        remember("sorgu gomme", embed_meta)
        vector_by_position = {
            int(row["ordinal"]): [float(v) for v in row["vector"]] for row in produced
        }

        # 2) Ara (saf SQL, model gerekmez).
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

        # 3) Istenmisse yeniden sirala (konteyner).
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
                    purpose="Degerlendirme (yeniden siralama)",
                    gpu=gpu,
                    cancel_requested=cancelled,
                )
                remember("yeniden siralama", rerank_meta)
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

        # 4) Metrikler.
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

        # 5) Istenmisse yanit uret (cikarim oturumu, HTTP).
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
            # Birden cok konteyner: biri CPU'da kosmussa kayit CPU der.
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
                    container_logs.append(f"--- dusen konteyner ---\n{failed_log}")
                evaluation.container_log = "\n\n".join(container_logs) or None
                evaluation.finished_at = utcnow()
        return {"status": "failed", "error": str(exc)[:200]}
