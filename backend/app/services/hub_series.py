"""What a Hub repository already holds of a GGUF series built in parts.

The model card of a series published in parts lists every file in the repository,
not only the part being published. The publish dialog asks for the card draft with
`append`; this module reads the repository's file list (with sizes) and its quality
report with the publish token. The token never leaves the server.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from app.core.errors import ConflictError
from app.services.credentials import get_hf_publish_token

QUALITY_SUFFIX = ".quality.json"


def _read(repo_id: str, token: str) -> dict[str, Any] | None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if not api.repo_exists(repo_id, repo_type="model"):
        return None
    info = api.model_info(repo_id, files_metadata=True)
    files = {s.rfilename: int(s.size or 0) for s in info.siblings or []}
    quality: dict[str, Any] | None = None
    name = next((n for n in sorted(files) if n.endswith(QUALITY_SUFFIX)), None)
    if name is not None:
        with tempfile.TemporaryDirectory() as directory:
            path = api.hf_hub_download(
                repo_id=repo_id, filename=name, repo_type="model", local_dir=directory
            )
            quality = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"files": files, "quality": quality}


async def existing_series(repo_id: str) -> dict[str, Any] | None:
    """{files: {name: size}, quality: report or None}; None if the repository does not exist."""
    token = await get_hf_publish_token()
    if not token:
        raise ConflictError(
            "Reading the repository needs the Hugging Face publish token "
            "(Settings > Credentials > publish token).",
            code="hf_publish_token_missing",
        )
    try:
        return await asyncio.to_thread(_read, repo_id, token)
    except Exception as exc:
        raise ConflictError(
            "The repository on the Hub could not be read, so the card cannot list the "
            "files already published. Check the repository id and the connection, then "
            "draft the card again.",
            code="hub_series_unreadable",
            detail={"repo_id": repo_id, "error": type(exc).__name__},
        ) from exc
