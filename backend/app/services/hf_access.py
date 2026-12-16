"""Bir isin Hugging Face'e hangi yetkiyle eristigi (P8).

Kayitli HF token'i eskiden HER is surecine ve konteynerine (egitim,
degerlendirme, disa aktarim, RAG, cikarim oturumu) `HF_TOKEN` olarak
veriliyordu. Is konteyneri kullanicinin sectigi modeli isler; Hub'dan gelen
bir model (`trust_remote_code`, pickle agirlik) konteynerde kod calistirip
token'i okuyabilir. Yazma yetkili bir token'la kurum (ya da kisi) adina
Hub'da depo olusturulabilir, silinebilir.

Simdi her is yalnizca ihtiyaci olani alir:

- `none`: token verilmez. Herkese acik modeller token'siz iner.
- `download`: kapali (gated) ya da ozel depodan indiren is: INDIRME token'i
  (okuma yetkisi yeterli; Ayarlar > Kimlik bilgileri).
- `publish`: yalnizca Hub'a yayin isi: ayri YAYIN token'i (yazma).

Karar is baslarken verilir: modelin katalog kaydi (`requires_hf_token`) ya
da katalogda olmayan bir Hub kimligi icin token'siz bir HEAD istegi
(indirme yok, sonuc onbellekte). Hub'a ulasilamazsa is BOZULMASIN diye
indirme token'i verilir (kapali agda model zaten onbellekten gelir).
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
# repo -> (zaman, herkese acik mi; None: bilinmiyor)
_public_cache: dict[str, tuple[float, bool | None]] = {}


def _probe_public(repo_id: str) -> bool | None:
    """Depo token'siz okunabiliyor mu (`config.json` HEAD; indirme yok)."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.utils import (
        EntryNotFoundError,
        GatedRepoError,
        RepositoryNotFoundError,
    )

    try:
        # token=False: ortamdaki HF_TOKEN'i KULLANMA (soru token'siz erisim).
        get_hf_file_metadata(hf_hub_url(repo_id, "config.json"), token=False, timeout=10)
    except EntryNotFoundError:
        return True  # depo acik, yalnizca config.json yok (or. GGUF deposu)
    except (GatedRepoError, RepositoryNotFoundError):
        return False  # kapali ya da ozel (Hub ozel depo icin 401/404 doner)
    except Exception:  # ag/Hub hatasi: karar verilemez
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
    # Yerel yol ya da is dizinine indirilmis versiyon (`model-version/`) Hub degil.
    return "/" in ref and not ref.startswith(("/", ".")) and ref.count("/") == 1


async def for_refs(refs: Iterable[str | None]) -> HfAccess:
    """Bu Hub kimliklerini yukleyecek is icin gereken erisim (`none`/`download`)."""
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
    """Onizleme icin: katalog kaydinin ozetinden (hf_id, local_path, requires_hf_token)."""
    if not meta or meta.get("local_path") or not meta.get("requires_hf_token"):
        return NONE
    return DOWNLOAD


async def for_base_model_id(base_model_id: object) -> HfAccess:
    """Katalog kaydindan (egitim isi, cikarim oturumu)."""
    if base_model_id is None:
        return NONE
    async with session_scope() as session:
        row = await session.get(BaseModelCatalog, base_model_id)
    if row is None or row.local_path or not row.requires_hf_token:
        return NONE
    return DOWNLOAD
