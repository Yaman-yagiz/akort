"""Whether the secrets in a backup can be decrypted with this .env (scripts/lib_keys.sh).

After the key split, stored secrets are encrypted with ENCRYPTION_KEY; the backup
manifest only carried SECRET_KEY's fingerprint. A restore with the same SECRET_KEY
but a different ENCRYPTION_KEY would pass the check and leave the secrets
unreadable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

LIB = Path(__file__).resolve().parents[2] / "scripts" / "lib_keys.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("shasum") is None, reason="no bash/shasum"
)

OLD, NEW, OTHER = "a" * 40, "b" * 40, "c" * 40


def _run(script: str, **env: str) -> str:
    result = subprocess.run(
        ["bash", "-c", f'. "{LIB}"; {script}'],  # noqa: S607
        capture_output=True,
        text=True,
        # On Arch shasum lives under /usr/bin/core_perl; PATH is passed as is.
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
    """The bug itself: the old check only looked at SECRET_KEY."""
    backup = {"enc_fp": _fingerprint(NEW), "secret_fp": _fingerprint(OLD)}
    assert _matches(**backup, SECRET_KEY=OLD, ENCRYPTION_KEY=NEW)
    assert not _matches(**backup, SECRET_KEY=OLD, ENCRYPTION_KEY=OTHER)


def test_the_previous_encryption_key_still_decrypts_after_rotation() -> None:
    backup = {"enc_fp": _fingerprint(NEW), "secret_fp": _fingerprint(OLD)}
    assert _matches(**backup, SECRET_KEY=OLD, ENCRYPTION_KEY=OTHER, ENCRYPTION_KEY_PREVIOUS=NEW)


def test_a_backup_from_before_key_separation_is_checked_against_secret_key() -> None:
    """An old manifest has no encryption_key_fingerprint; secrets were encrypted with SECRET_KEY
    and the platform also tries SECRET_KEY when ENCRYPTION_KEY is given."""
    assert _matches("", _fingerprint(OLD), SECRET_KEY=OLD)
    assert _matches("", _fingerprint(OLD), SECRET_KEY=OLD, ENCRYPTION_KEY=NEW)
    assert not _matches("", _fingerprint(OLD), SECRET_KEY=OTHER)


def test_a_backup_from_before_the_rename_still_matches() -> None:
    """Backups from the DaVinci era were fingerprinted with the `davinci-backup-key-check:` label.

    The label changed with the move to Akort; even with the right key in .env the
    restore said "anahtar uyusmuyor" (key mismatch) (Arch, 2026-11-21 backup).
    """
    import hashlib

    def legacy(key: str) -> str:
        return hashlib.sha256(f"davinci-backup-key-check:{key}".encode()).hexdigest()[:16]

    assert _matches(legacy(NEW), legacy(OLD), SECRET_KEY=OLD, ENCRYPTION_KEY=NEW)
    assert _matches("", legacy(OLD), SECRET_KEY=OLD)
    assert not _matches(legacy(NEW), legacy(OLD), SECRET_KEY=OLD, ENCRYPTION_KEY=OTHER)
    # New backups use the new label.
    assert _fingerprint(NEW) != legacy(NEW)


def test_both_scripts_use_the_shared_check() -> None:
    root = LIB.parent
    backup = (root / "backup.sh").read_text(encoding="utf-8")
    restore = (root / "restore.sh").read_text(encoding="utf-8")
    assert '"encryption_key_fingerprint": enc_fp' in backup
    assert "backup_keys_match" in restore


def test_the_dump_and_the_row_counts_come_from_one_snapshot() -> None:
    """On the live system the count drill in a separate session failed on a false mismatch.

    Spark, 2026-10-14: while training ran, gpu_telemetry was 1487 in the backup, 1486 in the dump.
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
