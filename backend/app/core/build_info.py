"""Source commit of the running code.

Images are built with the output of `scripts/git_revision.sh`: the 40-character
commit, with `-dirty` appended if the working tree is dirty. The value is written
in two places: the OCI `org.opencontainers.image.revision` label (docker inspect)
and the `AKORT_GIT_REVISION` environment variable in the API/worker image.

The repro package used to ask for the commit with `git rev-parse` inside the
container; since the image has no `.git`, every live run got the verdict
"not reproducible" with "commit could not be determined".
"""

from __future__ import annotations

import os
from typing import Any

REVISION_ENV = "AKORT_GIT_REVISION"
REVISION_LABEL = "org.opencontainers.image.revision"
DIRTY_SUFFIX = "-dirty"


def parse_revision(value: str | None) -> dict[str, Any]:
    """`<commit>` or `<commit>-dirty` -> {commit, dirty}. Unknown -> commit None."""
    raw = (value or "").strip()
    if not raw or raw == "unknown":
        return {"commit": None, "dirty": False}
    dirty = raw.endswith(DIRTY_SUFFIX)
    return {"commit": raw.removesuffix(DIRTY_SUFFIX) or None, "dirty": dirty}


def image_revision() -> dict[str, Any]:
    """The commit this process's image was built from."""
    return parse_revision(os.environ.get(REVISION_ENV))
