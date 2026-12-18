"""Encryption at rest in the object store (SSE-S3).

When MinIO is given a built-in KMS key (`MINIO_KMS_SECRET_KEY`), compose writes
`S3_ENCRYPTION=sse-s3` for the API. At startup the API sets default encryption on
the platform buckets (`ensure_bucket_encryption`): from then on every object
written stays encrypted on disk with AES-256. The reading side (API, job
containers, the browser's signed URLs) does nothing; decryption happens on the
server.

If the key is lost, encrypted objects CANNOT BE READ. The key is stored apart from
the backup (docs/install.md, "Encryption at rest").

Existing objects are not encrypted automatically: `encrypt_existing` rewrites them
in place (`make encrypt-objects`). The status is read with `report`
(`make verify-encryption`).
"""

from __future__ import annotations

from typing import Any

from botocore.exceptions import ClientError

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)

SSE_S3 = "AES256"
# Codes S3/MinIO returns when a bucket has no encryption configuration.
_NOT_CONFIGURED = {
    "ServerSideEncryptionConfigurationNotFoundError",
    "NoSuchEncryptionConfiguration",
}
# S3 limit for a single CopyObject; above it the copy is multipart.
SINGLE_COPY_LIMIT = 5 * 1024**3
COPY_PART_SIZE = 512 * 1024**2


def enabled() -> bool:
    return settings.s3_encryption == "sse-s3"


def platform_buckets() -> list[str]:
    return [
        settings.s3_bucket_datasets,
        settings.s3_bucket_artifacts,
        settings.s3_bucket_exports,
        settings.s3_bucket_cache,
    ]


async def bucket_encryption(client: Any, bucket: str) -> str | None:
    """Default encryption algorithm of the bucket; None if not configured."""
    try:
        response = await client.get_bucket_encryption(Bucket=bucket)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code", "") in _NOT_CONFIGURED:
            return None
        raise
    rules = response.get("ServerSideEncryptionConfiguration", {}).get("Rules", [])
    for rule in rules:
        algorithm = rule.get("ApplyServerSideEncryptionByDefault", {}).get("SSEAlgorithm")
        if algorithm:
            return str(algorithm)
    return None


async def ensure_bucket_encryption(client: Any, bucket: str) -> bool:
    """Sets default SSE-S3 on the bucket; leaves it if already set. True if it was set."""
    if await bucket_encryption(client, bucket):
        return False
    try:
        await client.put_bucket_encryption(
            Bucket=bucket,
            ServerSideEncryptionConfiguration={
                "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": SSE_S3}}]
            },
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        raise RuntimeError(
            f"Could not set up encryption on bucket '{bucket}' ({code}). S3_ENCRYPTION=sse-s3 "
            "but MinIO may not have been given a KMS key (MINIO_KMS_SECRET_KEY)."
        ) from exc
    log.info("s3.bucket_encryption_enabled", bucket=bucket)
    return True


async def _rewrite_encrypted(client: Any, bucket: str, key: str, head: dict[str, Any]) -> None:
    """Rewrites the object in place, encrypted; metadata is kept."""
    source = {"Bucket": bucket, "Key": key}
    size = int(head.get("ContentLength") or 0)
    if size < SINGLE_COPY_LIMIT:
        # A copy onto itself is only valid if something changes; here encryption changes.
        await client.copy_object(
            Bucket=bucket,
            Key=key,
            CopySource=source,
            ServerSideEncryption=SSE_S3,
            MetadataDirective="COPY",
        )
        return
    extra: dict[str, Any] = {"Metadata": head.get("Metadata") or {}}
    if head.get("ContentType"):
        extra["ContentType"] = head["ContentType"]
    upload = await client.create_multipart_upload(
        Bucket=bucket, Key=key, ServerSideEncryption=SSE_S3, **extra
    )
    upload_id = upload["UploadId"]
    parts = []
    try:
        for number, start in enumerate(range(0, size, COPY_PART_SIZE), start=1):
            end = min(start + COPY_PART_SIZE, size) - 1
            part = await client.upload_part_copy(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                PartNumber=number,
                CopySource=source,
                CopySourceRange=f"bytes={start}-{end}",
            )
            parts.append({"PartNumber": number, "ETag": part["CopyPartResult"]["ETag"]})
        await client.complete_multipart_upload(
            Bucket=bucket, Key=key, UploadId=upload_id, MultipartUpload={"Parts": parts}
        )
    except Exception:
        await client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
        raise


async def report(*, apply: bool = False) -> dict[str, Any]:
    """Encryption status per bucket; with `apply`, encrypts unencrypted objects.

    While encryption is off (`S3_ENCRYPTION` empty) only the status is read; nothing
    is written.
    """
    from app.services.storage import s3_client

    result: dict[str, Any] = {"enabled": enabled(), "buckets": {}}
    async with s3_client() as client:
        for bucket in platform_buckets():
            entry: dict[str, Any] = {
                "default_encryption": await bucket_encryption(client, bucket),
                "objects": 0,
                "unencrypted": 0,
                "encrypted_now": 0,
            }
            paginator = client.get_paginator("list_objects_v2")
            async for page in paginator.paginate(Bucket=bucket):
                for item in page.get("Contents", []):
                    entry["objects"] += 1
                    head = await client.head_object(Bucket=bucket, Key=item["Key"])
                    if head.get("ServerSideEncryption"):
                        continue
                    if apply and entry["default_encryption"]:
                        await _rewrite_encrypted(client, bucket, item["Key"], head)
                        entry["encrypted_now"] += 1
                    else:
                        entry["unencrypted"] += 1
            result["buckets"][bucket] = entry
    if apply:
        log.info(
            "s3.objects_encrypted",
            **{bucket: entry["encrypted_now"] for bucket, entry in result["buckets"].items()},
        )
    return result
