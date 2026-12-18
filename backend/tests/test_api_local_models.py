"""Local model API end to end (GitHub #4): scan, inspect, add, upload, remove.

Files in the real format are written to a temporary model dir; the API reads the
path on the server. Weight data is zero (the header is read, weights are not).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker
from .local_model_files import write_gguf, write_hf_dir

pytestmark = [pytest.mark.integration, requires_docker]

BASE = "/api/v1/base-models/local"


@pytest.fixture
def model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from app.core.config import settings

    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setattr(settings, "local_models_dir", str(root))
    monkeypatch.setattr(settings, "ollama_models_dir", "")
    return root


async def test_without_a_model_directory_the_feature_says_it_is_off(
    client: Any, admin_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import settings

    monkeypatch.setattr(settings, "local_models_dir", "")
    monkeypatch.setattr(settings, "ollama_models_dir", "")
    listing = (await client.get(BASE, headers=admin_headers)).json()
    assert listing["enabled"] is False and listing["uploads_enabled"] is False
    started = await client.post(
        f"{BASE}/uploads",
        json={"name": "m", "files": [{"path": "m.gguf", "size_bytes": 10}]},
        headers=admin_headers,
    )
    assert started.status_code == 409
    assert started.json()["code"] == "local_models_disabled"


async def test_scan_inspect_import_and_remove_a_gguf(
    client: Any, admin_headers: dict[str, str], model_dir: Path
) -> None:
    path = write_gguf(model_dir / "xiyan" / "model-Q4_K_M.gguf", name="XiYan Merged")

    listing = (await client.get(BASE, headers=admin_headers)).json()
    assert listing["enabled"] is True and listing["uploads_enabled"] is True
    candidate = next(item for item in listing["candidates"] if item["path"] == str(path))
    assert candidate["format"] == "gguf" and candidate["imported_base_model_id"] is None

    preview = (
        await client.post(f"{BASE}/inspect", json={"path": str(path)}, headers=admin_headers)
    ).json()
    assert preview["weights_quantization"] == "Q4_K_M" and preview["already_exists"] is False
    assert preview["task_types"] == ["inference"]

    created = await client.post(
        BASE, json={"path": str(path), "display_name": "XiYan SQL (GGUF)"}, headers=admin_headers
    )
    assert created.status_code == 201, created.text
    model = created.json()
    assert model["source"] == "local" and model["weights_format"] == "gguf"
    assert model["local_path"] == str(path) and model["hf_id"] is None
    assert model["display_name"] == "XiYan SQL (GGUF)"

    # Shows in the catalog as an inference model; not in the training template list.
    inference = (
        await client.get(
            "/api/v1/base-models", params={"task_type": "inference"}, headers=admin_headers
        )
    ).json()
    assert model["id"] in {item["id"] for item in inference["items"]}
    sft = (
        await client.get(
            "/api/v1/base-models", params={"task_type": "llm-sft"}, headers=admin_headers
        )
    ).json()
    assert model["id"] not in {item["id"] for item in sft["items"]}

    listing = (await client.get(BASE, headers=admin_headers)).json()
    imported = next(item for item in listing["candidates"] if item["path"] == str(path))
    assert imported["imported_base_model_id"] == model["id"]

    again = await client.post(BASE, json={"path": str(path)}, headers=admin_headers)
    assert again.status_code == 409 and again.json()["code"] == "base_model_exists"
    overwritten = await client.post(
        BASE, json={"path": str(path), "overwrite": True}, headers=admin_headers
    )
    assert overwritten.status_code == 201 and overwritten.json()["id"] == model["id"]
    # Re-adding without a name writes the name from the inspection; consent is given with that name.
    model = overwritten.json()
    assert model["display_name"] == "XiYan Merged (Q4_K_M)"

    audit = (
        await client.get(
            "/api/v1/audit-logs", params={"action": "base_model.import"}, headers=admin_headers
        )
    ).json()
    assert any(item["object_id"] == model["id"] for item in audit["items"])

    # A file in the user's own dir is not deleted.
    mismatch = await client.request(
        "DELETE",
        f"/api/v1/base-models/{model['id']}",
        json={"confirm_name": "baska ad"},
        headers=admin_headers,
    )
    assert mismatch.status_code == 422 and mismatch.json()["code"] == "confirmation_mismatch"
    confirm = {"confirm_name": model["display_name"]}
    refused = await client.request(
        "DELETE",
        f"/api/v1/base-models/{model['id']}",
        params={"delete_files": True},
        json=confirm,
        headers=admin_headers,
    )
    assert refused.status_code == 422 and refused.json()["code"] == "local_model_files_not_owned"
    removed = (
        await client.request(
            "DELETE", f"/api/v1/base-models/{model['id']}", json=confirm, headers=admin_headers
        )
    ).json()
    assert removed == {"deleted": True, "disabled": False, "files_deleted": False}
    assert path.exists()
    gone = await client.get(f"/api/v1/base-models/{model['id']}", headers=admin_headers)
    assert gone.status_code == 404


async def test_an_hf_folder_becomes_a_trainable_base_model(
    client: Any, admin_headers: dict[str, str], model_dir: Path
) -> None:
    folder = write_hf_dir(model_dir / "my-qwen")
    created = await client.post(BASE, json={"path": str(folder)}, headers=admin_headers)
    assert created.status_code == 201, created.text
    model = created.json()
    assert model["weights_format"] == "hf" and "llm-sft" in model["task_types"]
    sft = (
        await client.get(
            "/api/v1/base-models", params={"task_type": "llm-sft"}, headers=admin_headers
        )
    ).json()
    assert model["id"] in {item["id"] for item in sft["items"]}


async def test_a_path_outside_the_model_directory_is_refused(
    client: Any, admin_headers: dict[str, str], model_dir: Path, tmp_path: Path
) -> None:
    outside = write_gguf(tmp_path / "outside" / "m.gguf")
    for url in (f"{BASE}/inspect", BASE):
        response = await client.post(url, json={"path": str(outside)}, headers=admin_headers)
        assert response.status_code == 422
        assert response.json()["code"] == "local_model_path_outside"


async def test_browser_upload_in_chunks_then_import_and_delete_with_files(
    client: Any, admin_headers: dict[str, str], model_dir: Path, tmp_path: Path
) -> None:
    data = write_gguf(tmp_path / "src.gguf", name="Yuklenen").read_bytes()
    started = await client.post(
        f"{BASE}/uploads",
        json={"name": "yuklenen", "files": [{"path": "yuklenen.gguf", "size_bytes": len(data)}]},
        headers=admin_headers,
    )
    assert started.status_code == 201, started.text
    upload = started.json()
    url = f"{BASE}/uploads/{upload['id']}/files/0"
    raw = {**admin_headers, "Content-Type": "application/octet-stream"}

    first = await client.put(url, params={"offset": 0}, content=data[:40], headers=raw)
    assert first.json() == {"index": 0, "received_bytes": 40}
    mismatch = await client.put(url, params={"offset": 7}, content=data[40:], headers=raw)
    assert mismatch.status_code == 409 and mismatch.json()["code"] == "local_upload_offset_mismatch"
    status = (await client.get(f"{BASE}/uploads/{upload['id']}", headers=admin_headers)).json()
    assert status["files"][0]["received_bytes"] == 40 and status["complete"] is False
    await client.put(url, params={"offset": 40}, content=data[40:], headers=raw)

    done = await client.post(f"{BASE}/uploads/{upload['id']}/complete", headers=admin_headers)
    assert done.status_code == 200, done.text
    path = Path(done.json()["path"])
    assert path.read_bytes() == data

    model = (await client.post(BASE, json={"path": str(path)}, headers=admin_headers)).json()
    assert model["source"] == "upload"
    removed = (
        await client.request(
            "DELETE",
            f"/api/v1/base-models/{model['id']}",
            params={"delete_files": True},
            json={"confirm_name": model["display_name"]},
            headers=admin_headers,
        )
    ).json()
    assert removed == {"deleted": True, "disabled": False, "files_deleted": True}
    assert not path.parent.exists()


async def test_hub_catalog_rows_cannot_be_deleted_here(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as session:
        hub_id = (
            await session.execute(
                select(BaseModelCatalog.id).where(BaseModelCatalog.key == "qwen2.5-0.5b-instruct")
            )
        ).scalar_one()
    response = await client.request(
        "DELETE", f"/api/v1/base-models/{hub_id}", json={"confirm_name": "x"}, headers=admin_headers
    )
    assert response.status_code == 409 and response.json()["code"] == "base_model_not_local"


async def test_a_used_local_model_is_disabled_not_deleted(
    client: Any, admin_headers: dict[str, str], model_dir: Path, seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    path = write_gguf(model_dir / "used.gguf")
    model = (await client.post(BASE, json={"path": str(path)}, headers=admin_headers)).json()
    async with session_scope() as session:
        record = InferenceSession(
            project_id=seeded["project_id"],
            name="gecmis oturum",
            base_model_id=model["id"],
            source_json={},
            engine="llama.cpp",
            provider_kind="local-docker",
            config_json={},
            served_model_name="used",
            status="ready",
            ttl_minutes=30,
            memory_fraction=0.1,
        )
        session.add(record)
        await session.flush()
        session_id = record.id

    confirm = {"confirm_name": model["display_name"]}
    busy = await client.request(
        "DELETE", f"/api/v1/base-models/{model['id']}", json=confirm, headers=admin_headers
    )
    assert busy.status_code == 409 and busy.json()["code"] == "base_model_in_use"

    async with session_scope() as session:
        stored = await session.get(InferenceSession, session_id)
        assert stored is not None
        stored.status = "stopped"
    removed = (
        await client.request(
            "DELETE", f"/api/v1/base-models/{model['id']}", json=confirm, headers=admin_headers
        )
    ).json()
    assert removed == {"deleted": False, "disabled": True, "files_deleted": False}
    listing = (await client.get(BASE, headers=admin_headers)).json()
    candidate = next(item for item in listing["candidates"] if item["path"] == str(path))
    assert candidate["imported_base_model_id"] is None
    # When added again the same record reopens (past sessions stay bound to it).
    again = await client.post(BASE, json={"path": str(path)}, headers=admin_headers)
    assert again.status_code == 201 and again.json()["id"] == model["id"]


async def test_only_catalog_managers_reach_local_models(
    client: Any, researcher_headers: dict[str, str], model_dir: Path
) -> None:
    path = write_gguf(model_dir / "m.gguf")
    assert (await client.get(BASE, headers=researcher_headers)).status_code == 403
    for url, body in (
        (f"{BASE}/inspect", {"path": str(path)}),
        (BASE, {"path": str(path)}),
        (f"{BASE}/uploads", {"name": "m", "files": [{"path": "m.gguf", "size_bytes": 1}]}),
    ):
        assert (await client.post(url, json=body, headers=researcher_headers)).status_code == 403
