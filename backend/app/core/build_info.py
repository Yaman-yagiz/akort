"""Calisan kodun kaynak commit'i.

Imajlar `scripts/git_revision.sh`'in ciktisiyla derlenir: 40 haneli commit,
calisma agaci kirliyse sonuna `-dirty`. Deger iki yere yazilir: OCI
`org.opencontainers.image.revision` etiketi (docker inspect) ve API/worker
imajinda `AKORT_GIT_REVISION` ortam degiskeni.

Eskiden repro paketi commit'i konteyner icinde `git rev-parse` ile soruyordu;
imajda `.git` olmadigi icin canlidaki her kosu "commit saptanamadi" ile
tekrarlanamaz hukmu aliyordu.
"""

from __future__ import annotations

import os
from typing import Any

REVISION_ENV = "AKORT_GIT_REVISION"
REVISION_LABEL = "org.opencontainers.image.revision"
DIRTY_SUFFIX = "-dirty"


def parse_revision(value: str | None) -> dict[str, Any]:
    """`<commit>` ya da `<commit>-dirty` -> {commit, dirty}. Bilinmiyorsa commit None."""
    raw = (value or "").strip()
    if not raw or raw == "unknown":
        return {"commit": None, "dirty": False}
    dirty = raw.endswith(DIRTY_SUFFIX)
    return {"commit": raw.removesuffix(DIRTY_SUFFIX) or None, "dirty": dirty}


def image_revision() -> dict[str, Any]:
    """Bu surecin calistigi imajin derlendigi commit."""
    return parse_revision(os.environ.get(REVISION_ENV))
