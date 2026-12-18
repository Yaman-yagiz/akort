"""Management commands.

Usage:
    python -m app.cli seed [--no-demo]
    python -m app.cli sync-templates
    python -m app.cli create-user <email> <password> <name> <role>
    python -m app.cli export-openapi <output-file> [--check]
    python -m app.cli sweep-orphans
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from app.core.logging import configure_logging, get_logger

log = get_logger("cli")


async def _cmd_seed(no_demo: bool) -> None:
    from app.seed import seed_all

    await seed_all(with_demo_data=not no_demo)


async def _cmd_sync_templates() -> None:
    from app.db.session import session_scope
    from app.seed.templates import seed_templates

    async with session_scope() as session:
        await seed_templates(session)


async def _cmd_create_user(email: str, password: str, display_name: str, role: str) -> None:
    from app.db.session import session_scope
    from app.schemas.auth import UserCreate
    from app.services.users import create_user

    async with session_scope() as session:
        user = await create_user(
            session,
            UserCreate(email=email, password=password, display_name=display_name, roles=[role]),
        )
        log.info("cli.user_created", email=user.email, roles=user.role_names)


def render_openapi() -> str:
    """Schema text produced from the live application.

    The writer and the CHECKER call the same function. With two separate
    serializations (one `indent=2`, the other `indent=4`, say) the check
    would always see drift and nobody would look at it any more.
    """
    from app.main import app

    return json.dumps(app.openapi(), indent=2, ensure_ascii=False) + "\n"


def _cmd_export_openapi(output: str, check: bool) -> int:
    """Write the schema; with `--check` only compare.

    This file was not updated by hand and drifted: the snapshot in the repo
    showed 128 operations while the live API had 143. 16 endpoints were never
    documented, and one endpoint (`/audit-logs/actions`) was renamed but kept
    its old name. If the contract document is wrong, every count based on it is suspect.

    So that drift is caught automatically, the check runs in CI
    (`tests/test_openapi_snapshot.py` does the same comparison).
    """
    path = Path(output)
    rendered = render_openapi()
    if check:
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current == rendered:
            log.info("cli.openapi_in_sync", path=str(path))
            return 0
        print(
            f"The OpenAPI snapshot is out of date: {path}\nTo fix it: make openapi",
            file=sys.stderr,
        )
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")
    log.info("cli.openapi_exported", path=str(path))
    return 0


async def _cmd_sweep_orphans() -> None:
    from app.services.orphan import sweep_orphaned_jobs

    count = await sweep_orphaned_jobs()
    log.info("cli.orphans_swept", count=count)


async def _cmd_rotate_secrets() -> int:
    from app.services.secret_rotation import rotate_all

    report = await rotate_all()
    log.info("cli.secrets_rotated", **report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["unreadable"] else 0


async def _cmd_s3_encryption(apply: bool) -> int:
    from app.services import object_encryption

    report = await object_encryption.report(apply=apply)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["enabled"]:
        print("Sifreleme kapali: MINIO_KMS_SECRET_KEY verilmemis.", file=sys.stderr)
        return 1
    plain = sum(entry["unencrypted"] for entry in report["buckets"].values())
    missing = [b for b, entry in report["buckets"].items() if not entry["default_encryption"]]
    return 1 if plain or missing else 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(prog="app.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    seed_parser = sub.add_parser("seed", help="Demo verilerini olustur (idempotent)")
    seed_parser.add_argument("--no-demo", action="store_true", help="Demo veri setlerini atla")

    sub.add_parser("sync-templates", help="Sablon registry'sini DB'ye senkronize et")
    sub.add_parser("sweep-orphans", help="Bayat heartbeat'li job'lari orphaned isaretle")
    sub.add_parser(
        "rotate-secrets",
        help="Saklanan sirlari guncel ENCRYPTION_KEY ile yeniden sifrele (anahtar dondurme)",
    )

    encryption_parser = sub.add_parser(
        "s3-encryption",
        help="Nesne deposu sifreleme durumu; --apply ile sifresiz nesneleri yerinde sifreler",
    )
    encryption_parser.add_argument("--apply", action="store_true")

    user_parser = sub.add_parser("create-user", help="Kullanici olustur")
    user_parser.add_argument("email")
    user_parser.add_argument("password")
    user_parser.add_argument("display_name")
    user_parser.add_argument("role", choices=["admin", "researcher", "viewer"])

    openapi_parser = sub.add_parser("export-openapi", help="OpenAPI semasini disa aktar")
    openapi_parser.add_argument("output", nargs="?", default="docs/api/openapi.json")
    openapi_parser.add_argument(
        "--check",
        action="store_true",
        help="Yazma; dosya canli semayla ayni degilse 1 dondur",
    )

    args = parser.parse_args(argv)

    if args.command == "seed":
        asyncio.run(_cmd_seed(args.no_demo))
    elif args.command == "sync-templates":
        asyncio.run(_cmd_sync_templates())
    elif args.command == "create-user":
        asyncio.run(_cmd_create_user(args.email, args.password, args.display_name, args.role))
    elif args.command == "export-openapi":
        return _cmd_export_openapi(args.output, args.check)
    elif args.command == "sweep-orphans":
        asyncio.run(_cmd_sweep_orphans())
    elif args.command == "rotate-secrets":
        return asyncio.run(_cmd_rotate_secrets())
    elif args.command == "s3-encryption":
        return asyncio.run(_cmd_s3_encryption(args.apply))
    return 0


if __name__ == "__main__":
    sys.exit(main())
