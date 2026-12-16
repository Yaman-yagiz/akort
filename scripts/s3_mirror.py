#!/usr/bin/env python3
"""S3 kova <-> yerel dizin aynalama (yedek ve geri yukleme icin).

Neden: yedek ve geri yukleme betikleri `mc` (MinIO istemcisi) imajina
bagliydi; `quay.io/minio/mc` 2025-10'dan beri anonim cekilemiyor ve
temiz bir kurulumda `make backup` / `make restore-drill` duser
(BUG-DEPLOY-1). Bu arac yalnizca boto3 kullanir ve platformun API
imajinda (boto3 kurulu) calistirilir: yeni bir imaja bagimlilik yoktur ve
her S3 uyumlu sunucuyla (MinIO, SeaweedFS, Garage, kurumsal S3) calisir.

`mc mirror --preserve` yerel dosyaya yazarken nesne meta verisini
(`Content-Type`, platformun yazdigi `sha256`) KAYBEDIYORDU. Burada meta
veri ayri bir JSONL dosyasina (`--meta`) yazilir ve geri yuklemede nesneye
geri konur.

Kimlik bilgileri komut satirinda DEGIL ortamdadir (`ps` ciktisinda
gorunmez): AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY ya da MINIO_ROOT_USER /
MINIO_ROOT_PASSWORD.

Kullanim:
    s3_mirror.py --endpoint http://minio:9000 pull --bucket datasets \\
        --dest /backup/datasets --meta /backup/.meta/datasets.jsonl \\
        [--exclude 'runs/*/checkpoints/*']
    s3_mirror.py --endpoint ... push --bucket datasets --src /backup/datasets \\
        [--meta ...] [--remove] [--sse]
    s3_mirror.py --endpoint ... count datasets artifacts exports   # "kova<TAB>sayi"
    s3_mirror.py --endpoint ... wait [--timeout 60]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _credentials() -> tuple[str, str]:
    user = os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("MINIO_ROOT_USER") or ""
    password = (
        os.environ.get("AWS_SECRET_ACCESS_KEY") or os.environ.get("MINIO_ROOT_PASSWORD") or ""
    )
    if not user or not password:
        raise SystemExit(
            "No S3 credentials: set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or "
            "MINIO_ROOT_USER/MINIO_ROOT_PASSWORD."
        )
    return user, password


def client(endpoint: str) -> Any:
    import boto3
    from botocore.config import Config

    user, password = _credentials()
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=user,
        aws_secret_access_key=password,
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            retries={"max_attempts": 5, "mode": "standard"},
        ),
    )


def is_directory_marker(key: str) -> bool:
    """`dizin/` bicimli bos isaret nesneleri dosya degildir; sayilmaz, kopyalanmaz."""
    return key.endswith("/")


def excluded(key: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(key, pattern) for pattern in patterns)


def iter_keys(s3: Any, bucket: str) -> Iterator[str]:
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket):
        for item in page.get("Contents") or []:
            key = str(item["Key"])
            if not is_directory_marker(key):
                yield key


def local_path(root: Path, key: str) -> Path:
    """Nesne anahtarinin yerel yolu. Kok disina cikan anahtar REDDEDILIR."""
    target = (root / key).resolve()
    base = root.resolve()
    if target != base and base not in target.parents:
        raise ValueError(f"Unsafe object key (escapes the backup directory): {key!r}")
    return target


def pull(
    s3: Any,
    bucket: str,
    dest: Path,
    *,
    meta_path: Path | None = None,
    exclude: list[str] | None = None,
) -> int:
    """Kovayi dizine kopyalar. Kopyalanan nesne sayisini dondurur."""
    patterns = exclude or []
    dest.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    copied = 0
    for key in iter_keys(s3, bucket):
        if excluded(key, patterns):
            continue
        target = local_path(dest, key)
        target.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, key, str(target))
        head = s3.head_object(Bucket=bucket, Key=key)
        records.append(
            {
                "key": key,
                "content_type": head.get("ContentType"),
                "metadata": head.get("Metadata") or {},
            }
        )
        copied += 1
    if meta_path is not None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with meta_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return copied


def _load_meta(meta_path: Path | None) -> dict[str, dict[str, Any]]:
    if meta_path is None or not meta_path.exists():
        return {}
    result: dict[str, dict[str, Any]] = {}
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            result[str(record["key"])] = record
    return result


def ensure_bucket(s3: Any, bucket: str) -> bool:
    """Kova yoksa olusturur. Olusturulduysa True."""
    from botocore.exceptions import ClientError

    try:
        s3.head_bucket(Bucket=bucket)
        return False
    except ClientError:
        pass
    try:
        s3.create_bucket(Bucket=bucket)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code not in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
            raise
        return False
    return True


SSE_RULES = {"Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]}


def push(
    s3: Any,
    bucket: str,
    src: Path,
    *,
    meta_path: Path | None = None,
    remove: bool = False,
    sse: bool = False,
) -> int:
    """Dizini kovaya yukler. `remove`: dizinde olmayan nesneler silinir.

    `sse`: kurulumda duragan sifreleme aciksa (MINIO_KMS_SECRET_KEY) geri
    yuklenen nesneler de sifreli yazilir ve yeni olusan kovaya varsayilan
    sifreleme kurulur; yoksa geri yukleme sonrasi nesneler duz kalirdi.
    """
    ensure_bucket(s3, bucket)
    if sse:
        s3.put_bucket_encryption(Bucket=bucket, ServerSideEncryptionConfiguration=SSE_RULES)
    meta = _load_meta(meta_path)
    uploaded: set[str] = set()
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        key = path.relative_to(src).as_posix()
        record = meta.get(key) or {}
        extra: dict[str, Any] = {}
        if record.get("content_type"):
            extra["ContentType"] = record["content_type"]
        if record.get("metadata"):
            extra["Metadata"] = dict(record["metadata"])
        if sse:
            extra["ServerSideEncryption"] = "AES256"
        s3.upload_file(str(path), bucket, key, ExtraArgs=extra or None)
        uploaded.add(key)
    if remove:
        stale = [key for key in iter_keys(s3, bucket) if key not in uploaded]
        for start in range(0, len(stale), 1000):
            chunk = stale[start : start + 1000]
            s3.delete_objects(
                Bucket=bucket, Delete={"Objects": [{"Key": key} for key in chunk], "Quiet": True}
            )
    return len(uploaded)


def count(s3: Any, bucket: str) -> int:
    from botocore.exceptions import ClientError

    try:
        return sum(1 for _ in iter_keys(s3, bucket))
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code", "") == "NoSuchBucket":
            return 0
        raise


def wait(s3: Any, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            s3.list_buckets()
            return
        except Exception as exc:
            if time.monotonic() >= deadline:
                raise SystemExit(f"S3 was not ready within {timeout:.0f} s: {exc}") from exc
            time.sleep(1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", required=True)
    sub = parser.add_subparsers(dest="command", required=True)

    p_pull = sub.add_parser("pull", help="kova -> dizin")
    p_pull.add_argument("--bucket", required=True)
    p_pull.add_argument("--dest", required=True, type=Path)
    p_pull.add_argument("--meta", type=Path)
    p_pull.add_argument("--exclude", action="append", default=[])

    p_push = sub.add_parser("push", help="dizin -> kova")
    p_push.add_argument("--bucket", required=True)
    p_push.add_argument("--src", required=True, type=Path)
    p_push.add_argument("--meta", type=Path)
    p_push.add_argument("--remove", action="store_true")
    p_push.add_argument("--sse", action="store_true", help="nesneleri SSE-S3 ile sifreli yaz")

    p_count = sub.add_parser("count", help="kova basina nesne sayisi (TSV)")
    p_count.add_argument("buckets", nargs="+")

    p_wait = sub.add_parser("wait", help="S3 yanit verene kadar bekle")
    p_wait.add_argument("--timeout", type=float, default=60.0)

    args = parser.parse_args(argv)
    s3 = client(args.endpoint)
    if args.command == "pull":
        pull(s3, args.bucket, args.dest, meta_path=args.meta, exclude=args.exclude)
    elif args.command == "push":
        push(s3, args.bucket, args.src, meta_path=args.meta, remove=args.remove, sse=args.sse)
    elif args.command == "count":
        for bucket in args.buckets:
            print(f"{bucket}\t{count(s3, bucket)}")
    elif args.command == "wait":
        wait(s3, args.timeout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
