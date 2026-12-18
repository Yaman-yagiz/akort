"""Resolution of the repo root and data directories.

The same code runs both in local development (`/repo/backend/app/...`) and
inside a container (`/srv/app/...`); so directories are searched, not hard-coded.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

_HERE = Path(__file__).resolve()


@lru_cache(maxsize=8)
def find_directory(relative: str, env_var: str | None = None) -> Path | None:
    """Search parent directories for the `relative` path; return None if not found."""
    if env_var:
        override = os.environ.get(env_var)
        if override and Path(override).exists():
            return Path(override)

    candidates: list[Path] = []
    for parent in _HERE.parents:
        candidates.append(parent / relative)
        if parent.name in {"app", "backend", "srv"}:
            candidates.append(parent.parent / relative)
    candidates.append(Path("/srv") / relative)
    candidates.append(Path.cwd() / relative)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def demo_data_dir() -> Path | None:
    return find_directory("scripts/demo_data", "MTP_DEMO_DATA_DIR")


def fixture_dir() -> Path | None:
    return find_directory("training/fixtures", "MOCK_FIXTURE_DIR")
