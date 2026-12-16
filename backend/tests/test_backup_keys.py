"""Yedekteki sirlarin bu .env ile cozulup cozulemeyecegi (scripts/lib_keys.sh).

Anahtar ayrimindan sonra saklanan sirlari ENCRYPTION_KEY sifreler; yedek
manifesti yalnizca SECRET_KEY'in izini tasiyordu. Ayni SECRET_KEY ama farkli
bir ENCRYPTION_KEY ile geri yukleme denetimden gecip sirlari okunamaz
birakirdi.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

LIB = Path(__file__).resolve().parents[2] / "scripts" / "lib_keys.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("shasum") is None, reason="bash/shasum yok"
)

OLD, NEW, OTHER = "a" * 40, "b" * 40, "c" * 40


def _run(script: str, **env: str) -> str:
    result = subprocess.run(
        ["bash", "-c", f'. "{LIB}"; {script}'],  # noqa: S607
        capture_output=True,
        text=True,
        # shasum Arch'ta /usr/bin/core_perl altindadir; PATH aynen gecer.
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **env},
        check=False,
        timeout=10,
    )
    assert result.returncode in (0, 1), result.stderr
    return result.stdout.strip() if result.returncode == 0 else f"exit {result.returncode}"


def _fingerprint(key: str) -> str:
    return _run(f'key_fingerprint "{key}"')


def _matches(enc_fp: str, secret_fp: str, **env: str) -> bool:
    return _run(f'backup_keys_match "{enc_fp}" "{secret_fp}" && echo ok', **env) == "ok"


def test_the_encryption_master_follows_the_platform_rule() -> None:
    assert _run("encryption_master", SECRET_KEY=OLD) == OLD
    assert _run("encryption_master", SECRET_KEY=OLD, ENCRYPTION_KEY=NEW) == NEW


def test_a_different_encryption_key_is_caught_even_with_the_same_secret_key() -> None:
    """Hatanin kendisi: eski denetim yalnizca SECRET_KEY'e bakiyordu."""
    backup = {"enc_fp": _fingerprint(NEW), "secret_fp": _fingerprint(OLD)}
    assert _matches(**backup, SECRET_KEY=OLD, ENCRYPTION_KEY=NEW)
    assert not _matches(**backup, SECRET_KEY=OLD, ENCRYPTION_KEY=OTHER)


def test_the_previous_encryption_key_still_decrypts_after_rotation() -> None:
    backup = {"enc_fp": _fingerprint(NEW), "secret_fp": _fingerprint(OLD)}
    assert _matches(**backup, SECRET_KEY=OLD, ENCRYPTION_KEY=OTHER, ENCRYPTION_KEY_PREVIOUS=NEW)


def test_a_backup_from_before_key_separation_is_checked_against_secret_key() -> None:
    """Eski manifestte encryption_key_fingerprint yoktur; sirlar SECRET_KEY ile sifreliydi
    ve platform ENCRYPTION_KEY verildiginde de SECRET_KEY'i dener."""
    assert _matches("", _fingerprint(OLD), SECRET_KEY=OLD)
    assert _matches("", _fingerprint(OLD), SECRET_KEY=OLD, ENCRYPTION_KEY=NEW)
    assert not _matches("", _fingerprint(OLD), SECRET_KEY=OTHER)


def test_a_backup_from_before_the_rename_still_matches() -> None:
    """DaVinci donemi yedeklerinin izi `davinci-backup-key-check:` etiketiyle alindi.

    Etiket Akort'a gecerken degisti; dogru anahtar .env'de olsa bile geri
    yukleme "anahtar uyusmuyor" diyordu (Arch, 2026-11-21 yedegi).
    """
    import hashlib

    def legacy(key: str) -> str:
        return hashlib.sha256(f"davinci-backup-key-check:{key}".encode()).hexdigest()[:16]

    assert _matches(legacy(NEW), legacy(OLD), SECRET_KEY=OLD, ENCRYPTION_KEY=NEW)
    assert _matches("", legacy(OLD), SECRET_KEY=OLD)
    assert not _matches(legacy(NEW), legacy(OLD), SECRET_KEY=OLD, ENCRYPTION_KEY=OTHER)
    # Yeni yedekler yeni etiketi kullanir.
    assert _fingerprint(NEW) != legacy(NEW)


def test_both_scripts_use_the_shared_check() -> None:
    root = LIB.parent
    backup = (root / "backup.sh").read_text(encoding="utf-8")
    restore = (root / "restore.sh").read_text(encoding="utf-8")
    assert '"encryption_key_fingerprint": enc_fp' in backup
    assert "backup_keys_match" in restore


def test_the_dump_and_the_row_counts_come_from_one_snapshot() -> None:
    """Canli sistemde ayri oturumdaki sayim tatbikati sahte uyusmazlikla dusuruyordu.

    Spark, 2026-10-14: egitim koserken gpu_telemetry yedekte 1487, dokumde 1486.
    """
    backup = (LIB.parent / "backup.sh").read_text(encoding="utf-8")
    exported = backup.index("select pg_export_snapshot();")
    dumped = backup.index('--snapshot="$SNAPSHOT"')
    counted = backup.index('"$ROW_SQL" "select \'__end__\'"')
    committed = backup.index("'commit;'")
    assert exported < dumped < counted < committed
    assert "repeatable read" in backup


def test_backup_runs_on_the_bash_that_ships_with_macos() -> None:
    """macOS ships bash 3.2, which has no `coproc`: `make backup` failed there to parse.

    The snapshot session talks through named pipes instead; a bash 3.2 parse
    error would stop the backup before its first step.
    """
    backup = (LIB.parent / "backup.sh").read_text(encoding="utf-8")
    code = "\n".join(line for line in backup.splitlines() if not line.lstrip().startswith("#"))
    assert "coproc" not in code
    assert "mapfile" not in code and "readarray" not in code
