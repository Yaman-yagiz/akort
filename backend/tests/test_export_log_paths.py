"""Disa aktarim logu host yollarini sizdirmaz (BUG-ui-17).

Canli kayit (local-process, GGUF):

    [export] Checkpoint indirildi: 16 dosya -> /Users/<ad>/Desktop/akort/volumes/
    workspaces/export-<id>/output/checkpoint
    [export] /Users/<ad>/Desktop/akort/training/.venv/bin/python /Users/<ad>/llama.cpp/
    convert_hf_to_gguf.py ...

Ev dizini, depo konumu ve arac yerleri arayuzde gorunuyordu. Sunucu yanit
verirken calisma alanini `<workspace>` olarak etiketler, diger mutlak yollari
dosya adina indirir. Eski kayitlar da kapsansin diye temizlik okumada yapilir.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_registry import _make_real_run

pytestmark = [pytest.mark.integration, requires_docker]

EXPORT_ID = "0964bfe0-3912-4b44-ada8-a9e3264145f7"
HOST = "/Users/someone/Desktop/akort"
LIVE_LOG = (
    f"[export] Checkpoint indirildi: 16 dosya -> {HOST}/volumes/workspaces/"
    f"export-{EXPORT_ID}/output/checkpoint\n"
    "[export] Taban model CPU'da yukleniyor: Qwen/Qwen2.5-0.5B-Instruct\n"
    f"[export] {HOST}/training/.venv/bin/python /Users/someone/llama.cpp/convert_hf_to_gguf.py "
    f"{HOST}/volumes/workspaces/export-{EXPORT_ID}/output/merged --outfile "
    f"{HOST}/volumes/workspaces/export-{EXPORT_ID}/output/gguf/model-f16.gguf --outtype f16\n"
    f"[export] /opt/homebrew/bin/llama-quantize {HOST}/volumes/workspaces/export-{EXPORT_ID}"
    "/output/gguf/model-f16.gguf Q4_K_M\n"
    f'  File "{HOST}/training/.venv/lib/python3.12/site-packages/transformers/'
    'modeling_utils.py", line 12, in load\n'
)


def test_workspace_and_tool_paths_are_labelled() -> None:
    from app.api.v1.exports import scrub_host_paths

    cleaned = scrub_host_paths(LIVE_LOG)
    assert cleaned is not None
    assert "/Users/" not in cleaned
    assert "/opt/homebrew" not in cleaned
    assert "someone" not in cleaned
    # Calisma alani etiketlenir; icindeki goreli yol okunur kalir.
    assert "-> <workspace>/output/checkpoint" in cleaned
    assert "--outfile <workspace>/output/gguf/model-f16.gguf" in cleaned
    # Arac yollari dosya adina iner; komut hala anlasilir.
    assert "[export] python convert_hf_to_gguf.py <workspace>/output/merged" in cleaned
    assert "[export] llama-quantize <workspace>/output/gguf/model-f16.gguf Q4_K_M" in cleaned
    # Yigin izi paket icindeki yeri korur.
    assert '"<site-packages>/transformers/modeling_utils.py", line 12' in cleaned
    # Model kimligi (org/ad) ve olculen satirlar dokunulmaz.
    assert "Qwen/Qwen2.5-0.5B-Instruct" in cleaned


def test_urls_object_keys_and_container_workspace() -> None:
    from app.api.v1.exports import scrub_host_paths

    text = (
        "upload http://minio:9000/exports/mv1/model.gguf s3://exports/a/b.gguf "
        "exports/mv1/gguf/x/model.gguf oran 1/2; konteyner /workspace/output/merged ve /workspace"
    )
    cleaned = scrub_host_paths(text)
    assert "http://minio:9000/exports/mv1/model.gguf" in str(cleaned)
    assert "s3://exports/a/b.gguf" in str(cleaned)
    assert "exports/mv1/gguf/x/model.gguf" in str(cleaned)
    assert "oran 1/2" in str(cleaned)
    assert "konteyner <workspace>/output/merged ve <workspace>" in str(cleaned)
    assert scrub_host_paths(None) is None
    assert scrub_host_paths("") == ""


async def test_export_detail_and_list_do_not_leak_host_paths(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.outputs import ExportJob

    project_id = seeded["project_id"]
    run = await _make_real_run(project_id, {"eval/f1_macro": 0.8})
    async with session_scope() as session:
        job = ExportJob(
            project_id=project_id,
            model_version_id=uuid.UUID(run["version_id"]),
            target="gguf",
            status="failed",
            log_tail=LIVE_LOG,
            error_code="export_failed",
            error_message=f"Komut basarisiz: {HOST}/training/.venv/bin/python",
        )
        session.add(job)
        await session.flush()
        export_id = str(job.id)

    detail = await client.get(f"/api/v1/exports/{export_id}", headers=researcher_headers)
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert "/Users/" not in body["log_tail"]
    assert "<workspace>/output/checkpoint" in body["log_tail"]
    assert body["error_message"] == "Komut basarisiz: python"

    listed = await client.get(
        "/api/v1/exports",
        params={"project_id": str(project_id), "limit": 200},
        headers=researcher_headers,
    )
    row = next(item for item in listed.json()["items"] if item["id"] == export_id)
    assert row["error_message"] == "Komut basarisiz: python"
