"""Redis baglantisi, arq kuyruk erisimi ve pub/sub.

Kuyruklar: `gpu` (concurrency 1), `cpu` (export, dogrulama, GC),
`maintenance` (periyodik bakim).
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from redis.asyncio import Redis

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)

QUEUE_GPU = "gpu"
QUEUE_CPU = "cpu"
QUEUE_MAINTENANCE = "maintenance"


def container_queue(queue: str) -> str:
    """Konteyner baslatan bir isin kuyrugu.

    Birlesik bellekte (`UNIFIED_MEMORY_SINGLE_LANE`, DGX Spark) butun
    konteyner isleri GPU kuyruguna (tek es zamanli is) gider: ayni anda
    tek agir is. Aksi halde isin kendi kuyrugu.
    """
    return QUEUE_GPU if settings.unified_memory_single_lane else queue


def _loop_key() -> int:
    import asyncio

    try:
        return id(asyncio.get_running_loop())
    except RuntimeError:
        return 0


# Baglantilar calisan event loop'a gore ayrilir (bkz. app/db/session.py).
_arq_pools: dict[tuple[int, str], ArqRedis] = {}
_redis_clients: dict[int, Redis] = {}


def _redis_password() -> str | None:
    return settings.redis_password.get_secret_value() or None


def redis_settings(queue_name: str) -> RedisSettings:
    return RedisSettings(
        host=settings.redis_host,
        port=settings.redis_port,
        database=settings.redis_db,
        password=_redis_password(),
    )


# --- Is serilestirme --------------------------------------------------------
#
# arq'in varsayilani pickle'dir: kuyruktaki bir kaydi okuyan worker, kaydin
# icindeki nesneyi CALISTIRIR. Redis'e yazabilen biri (ayni agdaki bir
# konteyner) worker'da, dolayisiyla Docker soketi uzerinden host'ta kod
# calistirabilirdi. Is argumanlari zaten yalnizca kimlik dizeleridir: JSON
# yeter. Ureten (API, worker) ve tuketen (worker) AYNI ciftle kurulur.


def job_serializer(value: Any) -> bytes:
    return json.dumps(value, default=str, separators=(",", ":")).encode()


def job_deserializer(data: bytes) -> Any:
    return json.loads(data)


async def get_arq(queue_name: str = QUEUE_GPU) -> ArqRedis:
    key = (_loop_key(), queue_name)
    pool = _arq_pools.get(key)
    if pool is None:
        pool = await create_pool(
            redis_settings(queue_name),
            default_queue_name=queue_name,
            job_serializer=job_serializer,
            job_deserializer=job_deserializer,
        )
        _arq_pools[key] = pool
    return pool


async def get_redis() -> Redis:
    key = _loop_key()
    client = _redis_clients.get(key)
    if client is None:
        client = Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=_redis_password(),
            decode_responses=True,
        )
        _redis_clients[key] = client
    return client


async def close_connections() -> None:
    """Yalnizca mevcut loop'a ait baglantilari kapatir."""
    key = _loop_key()
    for pool_key in [k for k in _arq_pools if k[0] == key]:
        pool = _arq_pools.pop(pool_key)
        await pool.aclose()
    client = _redis_clients.pop(key, None)
    if client is not None:
        await client.aclose()


# Oncelik (TrainingJob.priority, 1-1000; kucuk olan once). arq isleri
# puan (zaman) sirasiyla alir; puan `simdi - (1000 - oncelik) x 1 saat`
# yazilir. Ayni oncelikte sira gelis sirasidir; daha acil is, onundekilerden
# en fazla (oncelik farki) saat once geldiyse one gecer. Hicbir is ileriye
# ERTELENMEZ: kuyruk bossa her is hemen baslar. Eskiden alan kaydediliyor ama
# siraya hic etki etmiyordu (docs/security.md).
PRIORITY_DEFAULT = 100
PRIORITY_MIN, PRIORITY_MAX = 1, 1000
PRIORITY_STEP = timedelta(hours=1)


def priority_time(priority: int, now: datetime | None = None) -> datetime:
    clamped = max(PRIORITY_MIN, min(PRIORITY_MAX, int(priority)))
    return (now or datetime.now(UTC)) - (PRIORITY_MAX - clamped) * PRIORITY_STEP


# Oncelik basina bu surecten verilen son puan (ms).
_last_score_ms: dict[int, int] = {}
_score_lock = threading.Lock()


def fifo_time(priority: int, when: datetime) -> datetime:
    """Ayni oncelikte puani bu surecteki bir oncekinden kesin sonraya alir.

    arq puani milisaniyeye yuvarlar (`to_unix_ms`). Ayni milisaniyede kuyruga
    giren iki isin puani esit olur ve Redis onlari is kimligine (rastgele)
    gore siralar: ayni oncelikte gelis sirasi bozulur (tarama denemeleri art
    arda acilir; test arada bir dusuyordu). Oncelik basina tutulur; farkli
    oncelikler arasindaki saat farkina dokunulmaz.
    """
    clamped = max(PRIORITY_MIN, min(PRIORITY_MAX, int(priority)))
    ms = int(round(when.timestamp() * 1000))
    with _score_lock:
        last = _last_score_ms.get(clamped, 0)
        if ms <= last:
            ms = last + 1
        _last_score_ms[clamped] = ms
    return datetime.fromtimestamp(ms / 1000, UTC)


async def enqueue(
    function: str,
    *args: Any,
    queue: str = QUEUE_GPU,
    priority: int = PRIORITY_DEFAULT,
    **kwargs: Any,
) -> str | None:
    pool = await get_arq(queue)
    if "_defer_by" not in kwargs and "_defer_until" not in kwargs:
        kwargs["_defer_until"] = fifo_time(priority, priority_time(priority))
        # arq kaydin omrunu `puan - simdi + 24 sa` hesaplar; gecmis puanla
        # negatif olurdu. Omur eskisi gibi 24 saat kalir.
        kwargs.setdefault("_expires", timedelta(milliseconds=pool.expires_extra_ms))
    job = await pool.enqueue_job(function, *args, _queue_name=queue, **kwargs)
    if job is None:
        log.warning("queue.enqueue_skipped", function=function, queue=queue)
        return None
    log.info("queue.enqueued", function=function, queue=queue, arq_job_id=job.job_id)
    return job.job_id


# Kuyruk bu platformda kucuktur (tek makine, ayni anda tek egitim); uye
# listesini okumak ucuzdur. Yine de bir ust sinir konur.
QUEUE_SCAN_LIMIT = 500


def _is_cron(member: bytes | str) -> bool:
    """arq periyodik gorevleri `cron:` onekiyle kuyruga yazar."""
    text = member.decode() if isinstance(member, bytes) else str(member)
    return text.startswith("cron:")


async def queue_length(queue: str) -> int:
    """Kuyrukta bekleyen is sayisi.

    arq, kuyruk adini Redis anahtari OLARAK KULLANIR (`default_queue_name`
    varsayilani zaten `arq:queue`'dur). Burada `arq:queue:gpu` araniyordu;
    boyle bir anahtar hic olusmadigi icin deger HEP 0 doniyordu - kenar
    cubugundaki nabiz, panodaki kuyruk sayaci ve Prometheus gauge'i dahil.
    """
    redis = await get_redis()
    try:
        # `zcard` iki sey yuzunden yaniltir:
        #
        # 1. Cron girdileri ayni sorted set'e yazilir. Nabiz ve sistem
        #    durumu gorevleri birikip toplu tuketiliyor; olculdu, bos bir
        #    kuyrukta sayi 8-12 arasinda dalgalaniyordu.
        # 2. arq, CALISAN isi de kuyrukta tutar ve bitince siler. "Kuyruk"
        #    etiketi bekleyen isi ifade eder; calisan is ayrica
        #    `active_runs` olarak gosteriliyor.
        members = [m for m in await redis.zrange(queue, 0, QUEUE_SCAN_LIMIT - 1) if not _is_cron(m)]
        if not members:
            return 0
        # Calisan islerin `arq:in-progress:<id>` kilidi vardir.
        pipeline = redis.pipeline()
        for member in members:
            key = member.decode() if isinstance(member, bytes) else str(member)
            pipeline.exists(f"arq:in-progress:{key}")
        running = await pipeline.execute()
        return sum(1 for flag in running if not flag)
    except Exception:
        return 0


def _text(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


async def queue_standing(queue: str, job_id: str) -> dict[str, Any] | None:
    """Bir isin kuyruktaki yeri: kacinci sirada ve ONUNDE ne calisiyor.

    Kayit kuyrukta yoksa (calisti, bitti ya da kayboldu) None. `running`,
    arq'in `arq:in-progress:` kilidi olan islerdir; her biri icin fonksiyon
    adi ve argumanlari (`arq:job:` kaydindan) doner. Cikarim oturumunun
    "kuyrukta" beklerken NEYI bekledigi boylece soylenebilir.
    """
    redis = await get_redis()
    members = [_text(m) for m in await redis.zrange(queue, 0, QUEUE_SCAN_LIMIT - 1)]
    members = [m for m in members if not _is_cron(m)]
    if job_id not in members:
        return None
    pipeline = redis.pipeline()
    for member in members:
        pipeline.exists(f"arq:in-progress:{member}")
    flags = await pipeline.execute()
    running_ids = [m for m, flag in zip(members, flags, strict=True) if flag]
    waiting = [m for m, flag in zip(members, flags, strict=True) if not flag]
    running: list[dict[str, Any]] = []
    for member in running_ids:
        raw = await redis.get(f"arq:job:{member}")
        try:
            data = job_deserializer(raw) if raw else {}
        except ValueError:
            data = {}
        running.append({"function": data.get("f"), "args": list(data.get("a") or [])})
    if job_id in running_ids:
        return {"position": 0, "ahead": 0, "running": running}
    ahead = waiting.index(job_id)
    return {"position": ahead + 1, "ahead": ahead, "running": running}


# --- Pub/Sub: canli olay yayini (SSE kaynagi) -------------------------------


def run_channel(run_id: str) -> str:
    return f"run:{run_id}:events"


def system_channel() -> str:
    return "system:events"


async def publish(channel: str, payload: dict[str, Any]) -> None:
    redis = await get_redis()
    await redis.publish(channel, json.dumps(payload, default=str))


async def subscribe(channel: str) -> AsyncIterator[dict[str, Any]]:
    redis = await get_redis()
    pubsub = redis.pubsub()
    await pubsub.subscribe(channel)
    try:
        async for message in pubsub.listen():
            if message.get("type") != "message":
                continue
            try:
                yield json.loads(message["data"])
            except (ValueError, TypeError):
                log.warning("pubsub.invalid_payload", channel=channel)
    finally:
        await pubsub.unsubscribe(channel)
        await pubsub.aclose()


async def redis_healthy() -> bool:
    try:
        redis = await get_redis()
        await redis.ping()
    except Exception:
        return False
    return True
