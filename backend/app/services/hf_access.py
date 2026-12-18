"""Which permission a job uses to access Hugging Face (P8).

The stored HF token used to be given to EVERY job process and container
(training, evaluation, export, RAG, inference session) as `HF_TOKEN`. The job
container processes the model the user picked; a model from the Hub
(`trust_remote_code`, pickle weights) can run code in the container and read the
token. With a token that has write permission, repositories can be created and
deleted on the Hub on behalf of the organization (or the person).

Now each job gets only what it needs:

- `none`: no token is given. Public models download without a token.
- `download`: a job that downloads from a gated or private repository: the
  DOWNLOAD token (read permission is enough; Settings > Credentials).
- `publish`: only the Hub publish job: the separate PUBLISH token (write).

The decision is made when the job starts: from the model's catalog record
(`requires_hf_token`) or, for a Hub id not in the catalog, from a HEAD request
without a token (no download, result cached). If the Hub cannot be reached, the
download token is given so the job does NOT BREAK (on a closed network the model
comes from the cache anyway).
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Literal

from sqlalchemy import select

from app.core.logging import get_logger
from app.db.session import session_scope
from app.models.model import BaseModelCatalog

log = get_logger(__name__)

HfAccess = Literal["none", "download", "publish"]
NONE: HfAccess = "none"
DOWNLOAD: HfAccess = "download"
PUBLISH: HfAccess = "publish"

_PUBLIC_TTL_SECONDS = 3600.0
_UNKNOWN_TTL_SECONDS = 60.0
# repo -> (time, is it public; None: unknown)
_public_cache: dict[str, tuple[float, bool | None]] = {}


def _probe_public(repo_id: str) -> bool | None:
    """Whether the repository can be read without a token (`config.json` HEAD; no download)."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.utils import (
        EntryNotFoundError,
        GatedRepoError,
        RepositoryNotFoundError,
    )

    try:
        # token=False: do NOT USE HF_TOKEN from the environment (the question is
        # access without a token).
        get_hf_file_metadata(hf_hub_url(repo_id, "config.json"), token=False, timeout=10)
    except EntryNotFoundError:
        return True  # repo is public, only config.json is missing (e.g. a GGUF repo)
    except (GatedRepoError, RepositoryNotFoundError):
        return False  # gated or private (the Hub returns 401/404 for a private repo)
    except Exception:  # network/Hub error: no decision can be made
        return None
    return True


async def _is_public(repo_id: str) -> bool | None:
    import asyncio

    now = time.monotonic()
    cached = _public_cache.get(repo_id)
    if cached is not None:
        checked_at, public = cached
        ttl = _UNKNOWN_TTL_SECONDS if public is None else _PUBLIC_TTL_SECONDS
        if now - checked_at < ttl:
            return public
    public = await asyncio.to_thread(_probe_public, repo_id)
    _public_cache[repo_id] = (now, public)
    return public


def _is_hub_ref(ref: str) -> bool:
    # A local path or a version downloaded into the job directory (`model-version/`)
    # is not the Hub.
    return "/" in ref and not ref.startswith(("/", ".")) and ref.count("/") == 1


async def for_refs(refs: Iterable[str | None]) -> HfAccess:
    """Access needed by the job that will load these Hub ids (`none`/`download`)."""
    wanted = sorted({ref.strip() for ref in refs if ref and ref.strip()})
    hub_refs = [ref for ref in wanted if _is_hub_ref(ref)]
    if not hub_refs:
        return NONE
    async with session_scope() as session:
        rows = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.hf_id.in_(hub_refs))
            )
        ).scalars()
        catalog = {row.hf_id: row for row in rows}
    for ref in hub_refs:
        row = catalog.get(ref)
        if row is not None:
            if row.requires_hf_token and not row.local_path:
                return DOWNLOAD
            continue
        if await _is_public(ref) is not True:
            log.info("hf_access.token_for_unlisted_repo", repo_id=ref)
            return DOWNLOAD
    return NONE


def for_catalog_meta(meta: dict[str, object]) -> HfAccess:
    """For the preview: from the catalog record summary (hf_id, local_path, requires_hf_token)."""
    if not meta or meta.get("local_path") or not meta.get("requires_hf_token"):
        return NONE
    return DOWNLOAD


async def for_base_model_id(base_model_id: object) -> HfAccess:
    """From the catalog record (training job, inference session)."""
    if base_model_id is None:
        return NONE
    async with session_scope() as session:
        row = await session.get(BaseModelCatalog, base_model_id)
    if row is None or row.local_path or not row.requires_hf_token:
        return NONE
    return DOWNLOAD
