"""MinIO / S3 erisimi.

Frontend MinIO'ya dogrudan baglanmaz; yalnizca backend'in urettigi presigned
URL'leri kullanir (Bolum 4.1). Yukleme/indirme islemlerinde retry +
exponential backoff uygulanir (Bolum 15.1).
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import aioboto3
from botocore.config import Config
from botocore.exceptions import ClientError

from app.core.config import settings
from app.core.logging import get_logger
from app.services import disk_release, object_encryption

log = get_logger(__name__)

_MAX_RETRIES = 4
_BASE_DELAY = 0.4

_boto_config = Config(
    signature_version="s3v4",
    s3={"addressing_style": "path"},
    retries={"max_attempts": 3, "mode": "standard"},
)


def _session() -> aioboto3.Session:
    return aioboto3.Session(
        aws_access_key_id=settings.minio_root_user,
        aws_secret_access_key=settings.minio_root_password.get_secret_value(),
        region_name=settings.s3_region,
    )


@asynccontextmanager
async def s3_client(*, public: bool = False) -> AsyncIterator[Any]:
    endpoint = settings.s3_public_endpoint if public else settings.s3_endpoint
    async with _session().client("s3", endpoint_url=endpoint, config=_boto_config) as client:
        yield client


async def _with_retry(label: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            return await fn(*args, **kwargs)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"NoSuchKey", "404", "NoSuchBucket", "NoSuchUpload"}:
                raise
            last_exc = exc
        except (TimeoutError, OSError) as exc:
            last_exc = exc
        delay = _BASE_DELAY * (2**attempt)
        log.warning("s3.retry", operation=label, attempt=attempt + 1, delay=delay)
        await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc


async def ensure_buckets() -> None:
    """Platformun kovalari yoksa olusturur. Idempotenttir.

    Kovalar eskiden tek seferlik bir `minio-init` (mc) konteyneriyle
    olusturuluyordu; o imaj artik cekilemiyor. Simdi API acilisi
    (`ensure_buckets_with_retry`) ve CPU worker acilisi cagirir. Ikisi ayni
    anda calisabilir: olusturma yarisini kaybeden taraf hata vermez.
    Yeni kovalar anonim erisime kapalidir (S3 varsayilani).
    """
    buckets = [
        settings.s3_bucket_datasets,
        settings.s3_bucket_artifacts,
        settings.s3_bucket_exports,
        settings.s3_bucket_cache,
    ]
    async with s3_client() as client:
        for bucket in buckets:
            try:
                await client.head_bucket(Bucket=bucket)
                continue
            except ClientError:
                pass
            try:
                await client.create_bucket(Bucket=bucket)
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code not in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
                    raise
                continue
            log.info("s3.bucket_created", bucket=bucket)
        if object_encryption.enabled():
            for bucket in buckets:
                await object_encryption.ensure_bucket_encryption(client, bucket)


# Acilista S3 henuz hazir olmayabilir (konteynerler ayni anda kalkar); artan
# beklemeyle toplam ~2 dakika denenir.
BUCKET_RETRY_ATTEMPTS = 8
BUCKET_RETRY_BASE_SECONDS = 1.0
BUCKET_RETRY_MAX_SECONDS = 30.0


async def ensure_buckets_with_retry(
    *,
    attempts: int = BUCKET_RETRY_ATTEMPTS,
    base_delay: float = BUCKET_RETRY_BASE_SECONDS,
    max_delay: float = BUCKET_RETRY_MAX_SECONDS,
) -> bool:
    """Kovalari olusturur; olmazsa yeniden dener. Basariliysa True.

    Hicbir zaman hata ATMAZ: S3'e ulasilamamasi API'nin acilmasini
    durdurmamali (saglik ucu `/health/ready` depolamayi ayrica raporlar).
    Denemeler tukenirse nedeniyle bir kez `error` loglanir.
    """
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            await ensure_buckets()
            if attempt > 1:
                log.info("s3.buckets_ready", attempt=attempt)
            return True
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"[:300]
            if attempt == attempts:
                break
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            log.warning("s3.buckets_retry", attempt=attempt, delay=delay, error=last_error)
            await asyncio.sleep(delay)
    log.error(
        "s3.buckets_unavailable",
        attempts=attempts,
        error=last_error,
        hint="S3_ENDPOINT ve MinIO kimlik bilgilerini denetleyin; kovalar ilk "
        "basarili baglantida (API ya da CPU worker acilisi) olusturulur.",
    )
    return False


async def put_bytes(
    bucket: str, key: str, data: bytes, *, content_type: str = "application/octet-stream"
) -> str:
    """Nesneyi yazar ve sha256 dondurur."""
    digest = hashlib.sha256(data).hexdigest()
    async with s3_client() as client:
        await _with_retry(
            "put_object",
            client.put_object,
            Bucket=bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
            Metadata={"sha256": digest},
        )
    return digest


async def get_bytes(bucket: str, key: str) -> bytes:
    async with s3_client() as client:
        response = await _with_retry("get_object", client.get_object, Bucket=bucket, Key=key)
        async with response["Body"] as stream:
            data: bytes = await stream.read()
    return data


STREAM_CHUNK_BYTES = 8 * 1024 * 1024


async def iter_chunks(
    bucket: str, key: str, *, chunk_size: int = STREAM_CHUNK_BYTES
) -> AsyncGenerator[bytes, None]:
    """Nesneyi parca parca okur; tum nesne ASLA bellege alinmaz.

    Erken birakan tuketici `contextlib.aclosing` ile kapatmalidir; aksi
    halde baglanti ureteci cop toplanana kadar acik kalir.
    """
    async with s3_client() as client:
        response = await _with_retry("get_object", client.get_object, Bucket=bucket, Key=key)
        body = response["Body"]
        # `async with body` alttaki HTTP yanitini dondurur (read() argumansiz);
        # parcali okuma StreamingBody'nin kendi `read(amt)`'i ile yapilir.
        async with body:
            while True:
                chunk: bytes = await body.read(chunk_size)
                if not chunk:
                    break
                yield chunk


async def stream_sha256(bucket: str, key: str) -> tuple[str, int]:
    """Nesnenin sha256'si ve boyutu, akisla (sabit bellek).

    Parcali yukleme tamamlanirken birlesmis nesne eskiden `get_bytes` ile
    API bellegine TAMAMEN aliniyordu; izin verilen ust sinir 64 MiB x
    10.000 parcaydi ve canli testte API konteyneri OOM ile yeniden basladi.
    Hash hesabi da olay dongusunu bloklamasin diye is parcaciginda yapilir
    (hashlib buyuk bloklarda GIL'i birakir).
    """
    hasher = hashlib.sha256()
    size = 0
    async for chunk in iter_chunks(bucket, key):
        await asyncio.to_thread(hasher.update, chunk)
        size += len(chunk)
    return hasher.hexdigest(), size


async def copy_object(bucket: str, source_key: str, target_key: str) -> None:
    """Sunucu tarafinda kopya (veri API'den gecmez)."""
    async with s3_client() as client:
        await _with_retry(
            "copy_object",
            client.copy_object,
            Bucket=bucket,
            Key=target_key,
            CopySource={"Bucket": bucket, "Key": source_key},
        )


async def object_exists(bucket: str, key: str) -> bool:
    async with s3_client() as client:
        try:
            await client.head_object(Bucket=bucket, Key=key)
        except ClientError:
            return False
    return True


async def head_object(bucket: str, key: str) -> dict[str, Any] | None:
    async with s3_client() as client:
        try:
            response: dict[str, Any] = await client.head_object(Bucket=bucket, Key=key)
        except ClientError:
            return None
    return response


async def list_objects(bucket: str, prefix: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    async with s3_client() as client:
        paginator = client.get_paginator("list_objects_v2")
        async for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                out.append(
                    {
                        "key": item["Key"],
                        "size": int(item["Size"]),
                        "last_modified": item["LastModified"],
                        "etag": item.get("ETag", "").strip('"'),
                    }
                )
    return out


async def delete_prefix(bucket: str, prefix: str) -> int:
    """Bir prefix altindaki tum nesneleri siler, silinen sayisini doner."""
    objects = await list_objects(bucket, prefix)
    if not objects:
        return 0
    async with s3_client() as client:
        for chunk_start in range(0, len(objects), 1000):
            chunk = objects[chunk_start : chunk_start + 1000]
            await _with_retry(
                "delete_objects",
                client.delete_objects,
                Bucket=bucket,
                Delete={"Objects": [{"Key": o["key"]} for o in chunk]},
            )
    # Alan hemen iade edilmez (nesne deposunun cop alani); disk durumu bunu soyler.
    await disk_release.record(sum(int(o["size"]) for o in objects))
    return len(objects)


async def delete_object(bucket: str, key: str) -> None:
    head = await head_object(bucket, key)
    async with s3_client() as client:
        await _with_retry("delete_object", client.delete_object, Bucket=bucket, Key=key)
    if head is not None:
        await disk_release.record(int(head.get("ContentLength") or 0))


async def presigned_get_url(
    bucket: str, key: str, *, expires_in: int | None = None, filename: str | None = None
) -> str:
    ttl = expires_in or settings.presigned_url_ttl_seconds
    params: dict[str, Any] = {"Bucket": bucket, "Key": key}
    if filename:
        params["ResponseContentDisposition"] = f'attachment; filename="{filename}"'
    async with s3_client(public=True) as client:
        url: str = await client.generate_presigned_url("get_object", Params=params, ExpiresIn=ttl)
    return url


# --- Cok parcali yukleme (chunked upload, Bolum 15.1) -----------------------


async def create_multipart(bucket: str, key: str, content_type: str) -> str:
    async with s3_client() as client:
        response = await client.create_multipart_upload(
            Bucket=bucket, Key=key, ContentType=content_type
        )
    return str(response["UploadId"])


async def upload_part(bucket: str, key: str, upload_id: str, part_number: int, data: bytes) -> str:
    async with s3_client() as client:
        response = await _with_retry(
            "upload_part",
            client.upload_part,
            Bucket=bucket,
            Key=key,
            UploadId=upload_id,
            PartNumber=part_number,
            Body=data,
        )
    return str(response["ETag"])


async def complete_multipart(
    bucket: str, key: str, upload_id: str, parts: list[dict[str, Any]]
) -> None:
    ordered = sorted(parts, key=lambda p: int(p["PartNumber"]))
    async with s3_client() as client:
        await _with_retry(
            "complete_multipart",
            client.complete_multipart_upload,
            Bucket=bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={"Parts": ordered},
        )


async def abort_multipart(bucket: str, key: str, upload_id: str) -> None:
    async with s3_client() as client:
        try:
            await client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
        except ClientError:
            log.warning("s3.abort_multipart_failed", bucket=bucket, key=key)


async def storage_healthy() -> bool:
    try:
        async with s3_client() as client:
            await client.list_buckets()
    except Exception:
        return False
    return True
